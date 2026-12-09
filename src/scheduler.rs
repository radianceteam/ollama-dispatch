//! Queues, admission rules and `pump()`. Event-driven: `pump()` runs when something changes
//! (arrival, first upstream line, completion, error, cancel, a probe change, a long request
//! reaching its aging time, a deadline) and never on a timer of its own.

use crate::backends::BackendState;
use crate::config::{normalize_model, Class, Client, Config, ModelCfg};
use crate::gpu::GpuGroupState;
use crate::http::{error_response, Resp};
use crate::log::{now_iso, Access, Log};
use crate::upstream::{self, Connector, Endpoint};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};
use tokio::sync::oneshot;
use tokio::task::AbortHandle;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lane {
    Chat,
    Embed,
}

impl Lane {
    pub fn idx(self) -> usize {
        match self {
            Lane::Chat => 0,
            Lane::Embed => 1,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Lane::Chat => "chat",
            Lane::Embed => "embed",
        }
    }
    pub const ALL: [Lane; 2] = [Lane::Chat, Lane::Embed];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// POST /api/chat
    Chat,
    /// POST /api/generate
    Generate,
    /// POST /api/embed, /api/embeddings
    Embed,
    /// POST /v1/chat/completions
    V1Chat,
    /// POST /v1/embeddings
    V1Embed,
}

pub struct Job {
    pub id: u64,
    pub client: usize,
    pub class: Class,
    pub lane: Lane,
    pub kind: Kind,
    pub path: &'static str,
    pub model: String,
    pub est: u64,
    pub long: bool,
    pub enqueued_at: Instant,
    pub deadline: Instant,
    /// The client wants a streamed answer (Ollama: `stream` is not `false`).
    pub client_stream: bool,
    pub upstream_body: bytes::Bytes,
    pub attempts: u32,
    pub v1: bool,
    pub access: Access,
    pub resp_tx: Option<oneshot::Sender<Resp>>,
    timers: Vec<AbortHandle>,
}

impl Job {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        client: usize,
        class: Class,
        kind: Kind,
        path: &'static str,
        model: String,
        est: u64,
        long: bool,
        deadline: Instant,
        client_stream: bool,
        upstream_body: bytes::Bytes,
        access: Access,
        resp_tx: oneshot::Sender<Resp>,
    ) -> Job {
        let lane = match kind {
            Kind::Chat | Kind::Generate | Kind::V1Chat => Lane::Chat,
            Kind::Embed | Kind::V1Embed => Lane::Embed,
        };
        Job {
            id: 0,
            client,
            class,
            lane,
            kind,
            path,
            model,
            est,
            long,
            enqueued_at: Instant::now(),
            deadline,
            client_stream,
            upstream_body,
            attempts: 0,
            v1: matches!(kind, Kind::V1Chat | Kind::V1Embed),
            access,
            resp_tx: Some(resp_tx),
            timers: Vec::new(),
        }
    }

    fn disarm(&mut self) {
        for t in self.timers.drain(..) {
            t.abort();
        }
    }

    /// Answer with an error and let the access line go out.
    pub fn reject(mut self, status: u16, code: &str, msg: &str, retry_after: Option<u32>) {
        self.access.status = status;
        if let Some(tx) = self.resp_tx.take() {
            let _ = tx.send(error_response(self.v1, status, code, msg, retry_after));
        }
    }
}

pub struct Rejection {
    pub status: u16,
    pub code: &'static str,
    pub msg: String,
    pub retry_after: Option<u32>,
}

#[derive(Default)]
pub struct Counters {
    pub admitted: u64,
    pub completed: u64,
    pub cancelled: u64,
    pub deadline503: u64,
    pub queue_full429: u64,
    pub guard413: u64,
    pub not_pinned404: u64,
    pub upstream502: u64,
    pub preempted503: u64,
    pub stripped_options: BTreeMap<String, u64>,
}

type ClassQueues = Vec<VecDeque<Job>>; // per client

pub struct State {
    pub backends: Vec<BackendState>,
    pub gpu_groups: BTreeMap<String, GpuGroupState>,
    active_cancels: HashMap<u64, (usize, oneshot::Sender<()>)>,
    queues: [[ClassQueues; 2]; 2], // [lane][class][client]
    rr: [[usize; 2]; 2],
    next_id: u64,
    pub draining: bool,
    pub counters: Counters,
    waits: HashMap<(usize, usize), VecDeque<u64>>,
    pub running: usize,
}

pub struct Shared {
    pub cfg: Config,
    pub clients: Vec<Client>,
    pub log: Arc<Log>,
    pub pinned: BTreeMap<String, ModelCfg>,
    pub endpoints: Vec<Endpoint>,
    pub connector: Connector,
    pub gpu_gates: HashMap<String, Arc<tokio::sync::Mutex<()>>>,
    state: Mutex<State>,
}

impl Shared {
    pub fn new(cfg: Config, clients: Vec<Client>, log: Arc<Log>) -> Result<Arc<Shared>, String> {
        let n = clients.len();
        let mk = || -> ClassQueues { (0..n).map(|_| VecDeque::new()).collect() };
        let endpoints = cfg
            .backends
            .iter()
            .map(Endpoint::from_cfg)
            .collect::<Result<Vec<_>, _>>()?;
        let gpu_groups: BTreeMap<String, GpuGroupState> = cfg
            .gpu_groups
            .keys()
            .map(|k| (k.clone(), GpuGroupState::new()))
            .collect();
        let gpu_gates: HashMap<String, Arc<tokio::sync::Mutex<()>>> = cfg
            .gpu_groups
            .keys()
            .map(|k| (k.clone(), Arc::new(tokio::sync::Mutex::new(()))))
            .collect();
        let state = State {
            backends: cfg.backends.iter().map(|_| BackendState::new()).collect(),
            gpu_groups,
            active_cancels: HashMap::new(),
            queues: [[mk(), mk()], [mk(), mk()]],
            rr: [[0; 2]; 2],
            next_id: 1,
            draining: false,
            counters: Counters::default(),
            waits: HashMap::new(),
            running: 0,
        };
        let pinned = cfg.pinned_models();
        Ok(Arc::new(Shared {
            cfg,
            clients,
            log,
            pinned,
            endpoints,
            connector: upstream::make_connector(),
            gpu_gates,
            state: Mutex::new(state),
        }))
    }

    pub fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn count_stripped(&self, removed: &[String]) {
        if removed.is_empty() {
            return;
        }
        let mut st = self.lock();
        for r in removed {
            *st.counters.stripped_options.entry(r.clone()).or_insert(0) += 1;
        }
    }

    pub fn count_404(&self) {
        self.lock().counters.not_pinned404 += 1;
    }

    pub fn count_413(&self) {
        self.lock().counters.guard413 += 1;
    }

    /// Put a request in line. On refusal the job comes back with the reason.
    pub fn submit(self: &Arc<Self>, mut job: Job) -> Result<QueueGuard, Box<(Job, Rejection)>> {
        let mut st = self.lock();
        if st.draining {
            return Err(Box::new((
                job,
                Rejection {
                    status: 503,
                    code: "draining",
                    msg: "The dispatcher is shutting down. Retry in a few seconds.".into(),
                    retry_after: Some(15),
                },
            )));
        }
        let model = job.model.clone();
        let any_up = self
            .cfg
            .backends
            .iter()
            .enumerate()
            .any(|(i, b)| st.backends[i].healthy && b.models.contains_key(&model));
        if !any_up {
            return Err(Box::new((
                job,
                Rejection {
                    status: 503,
                    code: "backend_down",
                    msg: format!(
                        "Every model server that holds {} is down right now. Retry in a few seconds.",
                        model
                    ),
                    retry_after: Some(15),
                },
            )));
        }
        let queued: usize = Lane::ALL
            .iter()
            .flat_map(|l| Class::ALL.iter().map(move |c| (*l, *c)))
            .map(|(l, c)| st.queues[l.idx()][c.idx()][job.client].len())
            .sum();
        let max = self.clients[job.client].max_queued;
        if queued >= max {
            st.counters.queue_full429 += 1;
            return Err(Box::new((
                job,
                Rejection {
                    status: 429,
                    code: "queue_full",
                    msg: format!(
                        "This client already has {queued} requests waiting (the limit is {max}). Wait for some to finish and retry."
                    ),
                    retry_after: Some(10),
                },
            )));
        }
        job.id = st.next_id;
        st.next_id += 1;
        let guard = QueueGuard {
            shared: self.clone(),
            id: job.id,
            lane: job.lane,
            class: job.class,
            client: job.client,
        };
        self.enqueue_locked(&mut st, job, false);
        self.pump_locked(&mut st);
        Ok(guard)
    }

    fn enqueue_locked(self: &Arc<Self>, st: &mut State, mut job: Job, front: bool) {
        job.disarm();
        let (id, lane, class, client) = (job.id, job.lane, job.class, job.client);
        let dl = tokio::time::Instant::from_std(job.deadline);
        let me = self.clone();
        job.timers.push(
            tokio::spawn(async move {
                tokio::time::sleep_until(dl).await;
                me.expire(id, lane, class, client);
            })
            .abort_handle(),
        );
        if job.long && lane == Lane::Chat {
            let at = tokio::time::Instant::from_std(job.enqueued_at)
                + Duration::from_secs_f64(self.cfg.long_aging_seconds);
            let me = self.clone();
            job.timers.push(
                tokio::spawn(async move {
                    tokio::time::sleep_until(at).await;
                    me.pump();
                })
                .abort_handle(),
            );
        }
        let q = &mut st.queues[lane.idx()][class.idx()][client];
        if front {
            q.push_front(job);
        } else {
            q.push_back(job);
        }
    }

    /// Put a request back at the head of its client's line after a failed attempt.
    pub fn requeue(self: &Arc<Self>, job: Job) {
        let mut st = self.lock();
        if st.draining {
            drop(st);
            job.reject(
                503,
                "draining",
                "The dispatcher is shutting down. Retry in a few seconds.",
                Some(15),
            );
            return;
        }
        self.enqueue_locked(&mut st, job, true);
        self.pump_locked(&mut st);
    }

    pub fn pump(self: &Arc<Self>) {
        let mut st = self.lock();
        self.pump_locked(&mut st);
    }

    fn take_queued(
        st: &mut State,
        id: u64,
        lane: Lane,
        class: Class,
        client: usize,
    ) -> Option<Job> {
        let q = &mut st.queues[lane.idx()][class.idx()][client];
        let pos = q.iter().position(|j| j.id == id)?;
        let mut j = q.remove(pos)?;
        j.disarm();
        Some(j)
    }

    fn expire(self: &Arc<Self>, id: u64, lane: Lane, class: Class, client: usize) {
        let job = {
            let mut st = self.lock();
            let j = Self::take_queued(&mut st, id, lane, class, client);
            if j.is_some() {
                st.counters.deadline503 += 1;
            }
            self.pump_locked(&mut st);
            j
        };
        if let Some(j) = job {
            j.reject(
                503,
                "queue_timeout",
                "The request waited in the queue until its deadline and was never started. Retry later, or mark it batch if it can wait.",
                Some(15),
            );
        }
    }

    fn cancel_queued(self: &Arc<Self>, id: u64, lane: Lane, class: Class, client: usize) {
        let job = {
            let mut st = self.lock();
            let j = Self::take_queued(&mut st, id, lane, class, client);
            if j.is_some() {
                st.counters.cancelled += 1;
            }
            self.pump_locked(&mut st);
            j
        };
        if let Some(mut j) = job {
            j.access.cancelled = true;
            j.access.status = 499;
        }
    }

    pub fn note_cancelled(&self) {
        self.lock().counters.cancelled += 1;
    }
    pub fn note_completed(&self) {
        self.lock().counters.completed += 1;
    }
    pub fn note_502(&self) {
        self.lock().counters.upstream502 += 1;
    }
    pub fn note_preempted(&self) {
        self.lock().counters.preempted503 += 1;
    }

    pub fn set_health(self: &Arc<Self>, b: usize, healthy: bool) {
        let mut st = self.lock();
        if st.backends[b].healthy != healthy {
            st.backends[b].healthy = healthy;
            self.log.event(
                "backend_health",
                json!({"backend": self.cfg.backends[b].name, "healthy": healthy}),
            );
            self.pump_locked(&mut st);
        }
    }

    /// SIGTERM: refuse everything queued, refuse new work.
    pub fn begin_drain(self: &Arc<Self>) {
        let mut jobs = Vec::new();
        {
            let mut st = self.lock();
            st.draining = true;
            for lane in &mut st.queues {
                for class in lane.iter_mut() {
                    for dq in class.iter_mut() {
                        jobs.extend(dq.drain(..));
                    }
                }
            }
        }
        for mut j in jobs {
            j.disarm();
            j.reject(
                503,
                "draining",
                "The dispatcher is shutting down. Retry in a few seconds.",
                Some(15),
            );
        }
    }

    pub fn running(&self) -> usize {
        self.lock().running
    }

    // ---- admission ---------------------------------------------------------------------

    fn pump_locked(self: &Arc<Self>, st: &mut State) {
        if st.draining {
            return;
        }
        for lane in Lane::ALL {
            while let Some((class, client, pos, b)) = self.find_next(st, lane) {
                self.admit(st, lane, class, client, pos, b);
            }
        }
        self.preempt_lower_priority_backends(st);
    }

    /// If any queued job can run on a healthy backend `hi` in a `gpuGroup` currently held by a
    /// lower-priority backend `lo`, cancel in-flight jobs on `lo` so it yields the GPU immediately.
    fn preempt_lower_priority_backends(&self, st: &mut State) {
        if self.cfg.gpu_groups.is_empty() {
            return;
        }
        let mut to_preempt: Vec<(usize, String, usize)> = Vec::new();
        for lane in Lane::ALL {
            for class in Class::ALL {
                for dq in &st.queues[lane.idx()][class.idx()] {
                    for job in dq {
                        for (i, cb) in self.cfg.backends.iter().enumerate() {
                            let Some(g) = cb.gpu_group.as_deref() else {
                                continue;
                            };
                            if !st.backends[i].healthy || !cb.models.contains_key(&job.model) {
                                continue;
                            }
                            let Some(gs) = st.gpu_groups.get(g) else {
                                continue;
                            };
                            if gs.active_count > 0 {
                                if let Some(cur) = gs.active_backend {
                                    if cur != i
                                        && cb.gpu_priority > self.cfg.backends[cur].gpu_priority
                                        && !to_preempt.iter().any(|(b, _, _)| *b == cur)
                                    {
                                        to_preempt.push((cur, g.to_string(), i));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for (lo_backend, group, hi_backend) in to_preempt {
            let ids: Vec<u64> = st
                .active_cancels
                .iter()
                .filter(|(_, (b, _))| *b == lo_backend)
                .map(|(id, _)| *id)
                .collect();
            if ids.is_empty() {
                continue;
            }
            for id in &ids {
                if let Some((_, tx)) = st.active_cancels.remove(id) {
                    let _ = tx.send(());
                }
            }
            if let Some(gs) = st.gpu_groups.get_mut(&group) {
                gs.preemptions += 1;
                gs.last_preempt_at = Some(now_iso());
            }
            self.log.event(
                "gpu_preempt",
                json!({
                    "group": group,
                    "backend": self.cfg.backends[hi_backend].name,
                    "preemptedBackend": self.cfg.backends[lo_backend].name,
                    "cancelledJobs": ids.len(),
                }),
            );
        }
    }

    /// First request, in class order then client round-robin order, that has an admissible backend.
    fn find_next(&self, st: &State, lane: Lane) -> Option<(Class, usize, usize, usize)> {
        let n = self.clients.len();
        let now = Instant::now();
        for class in Class::ALL {
            let rr = st.rr[lane.idx()][class.idx()];
            for k in 0..n {
                let c = (rr + k) % n;
                for (pos, job) in st.queues[lane.idx()][class.idx()][c].iter().enumerate() {
                    if let Some(b) = self.pick_backend(st, job, now) {
                        return Some((class, c, pos, b));
                    }
                }
            }
        }
        None
    }

    /// A queued, non-long interactive request that could go to backend `b` (pinned there).
    fn interactive_waiting_for(&self, st: &State, b: usize, except: u64) -> bool {
        let cfgb = &self.cfg.backends[b];
        st.queues[Lane::Chat.idx()][Class::Interactive.idx()]
            .iter()
            .flat_map(|dq| dq.iter())
            .any(|j| j.id != except && !j.long && cfgb.models.contains_key(&j.model))
    }

    fn pick_backend(&self, st: &State, job: &Job, now: Instant) -> Option<usize> {
        let mut best: Option<((bool, usize, usize), usize)> = None;
        for (i, cb) in self.cfg.backends.iter().enumerate() {
            let bs = &st.backends[i];
            if !bs.healthy || !cb.models.contains_key(&job.model) {
                continue;
            }
            if let Some(g) = &cb.gpu_group {
                if let Some(gs) = st.gpu_groups.get(g) {
                    if gs.active_count > 0 && gs.active_backend != Some(i) {
                        continue;
                    }
                }
            }
            let load = match job.lane {
                Lane::Chat => {
                    if bs.in_flight >= cb.max_in_flight {
                        continue;
                    }
                    if job.class == Class::Batch
                        && bs.in_flight >= cb.max_in_flight - cb.reserve_interactive
                    {
                        continue;
                    }
                    if job.long {
                        if bs.long_in_prefill {
                            continue;
                        }
                        let aged = now.saturating_duration_since(job.enqueued_at).as_secs_f64()
                            >= self.cfg.long_aging_seconds;
                        if !aged
                            && (bs.interactive_in_flight > 0
                                || self.interactive_waiting_for(st, i, job.id))
                        {
                            continue;
                        }
                    }
                    bs.in_flight
                }
                Lane::Embed => {
                    if bs.embed_in_flight >= cb.embed_max_in_flight {
                        continue;
                    }
                    bs.embed_in_flight
                }
            };
            let key = (!bs.loaded.contains(&job.model), load, i);
            if best.as_ref().is_none_or(|(k, _)| key < *k) {
                best = Some((key, i));
            }
        }
        best.map(|(_, i)| i)
    }

    fn admit(
        self: &Arc<Self>,
        st: &mut State,
        lane: Lane,
        class: Class,
        client: usize,
        pos: usize,
        b: usize,
    ) {
        let Some(mut job) = st.queues[lane.idx()][class.idx()][client].remove(pos) else {
            return;
        };
        job.disarm();
        st.rr[lane.idx()][class.idx()] = (client + 1) % self.clients.len();
        let wait = Instant::now()
            .saturating_duration_since(job.enqueued_at)
            .as_millis() as u64;
        let bs = &mut st.backends[b];
        let mut prefill_open = false;
        match lane {
            Lane::Chat => {
                bs.in_flight += 1;
                if class == Class::Interactive {
                    bs.interactive_in_flight += 1;
                }
                if job.long {
                    bs.long_in_prefill = true;
                } else {
                    bs.short_in_prefill += 1;
                }
                prefill_open = true;
            }
            Lane::Embed => bs.embed_in_flight += 1,
        }
        if let Some(g) = &self.cfg.backends[b].gpu_group {
            if let Some(gs) = st.gpu_groups.get_mut(g) {
                gs.active_count += 1;
                gs.active_backend = Some(b);
            }
        }
        let (preempt_tx, preempt_rx) = oneshot::channel();
        st.active_cancels.insert(job.id, (b, preempt_tx));
        st.running += 1;
        st.counters.admitted += 1;
        let w = st.waits.entry((class.idx(), client)).or_default();
        if w.len() >= 200 {
            w.pop_front();
        }
        w.push_back(wait);
        job.access.backend = Some(self.cfg.backends[b].name.clone());
        job.access.wait_ms = Some(wait);
        let slot = Slot {
            shared: self.clone(),
            job_id: job.id,
            backend: b,
            lane,
            class,
            long: job.long,
            prefill_open,
        };
        tokio::spawn(upstream::run(self.clone(), job, slot, wait, preempt_rx));
    }

    // ---- /status -----------------------------------------------------------------------

    pub fn status_json(&self) -> Value {
        let st = self.lock();
        let backends: Vec<Value> = self
            .cfg
            .backends
            .iter()
            .enumerate()
            .map(|(i, cb)| {
                let bs = &st.backends[i];
                let mut loaded: Vec<&String> = bs.loaded.iter().collect();
                loaded.sort();
                json!({
                    "name": cb.name,
                    "healthy": bs.healthy,
                    "lastProbeAt": bs.last_probe_at,
                    "pinned": cb.models.keys().collect::<Vec<_>>(),
                    "loaded": loaded,
                    "missing": bs.missing,
                    "inFlight": bs.in_flight,
                    "embedInFlight": bs.embed_in_flight,
                    "longInPrefill": bs.long_in_prefill,
                    "maxInFlight": cb.max_in_flight,
                    "reserveInteractive": cb.reserve_interactive,
                })
            })
            .collect();
        let mut queues = serde_json::Map::new();
        for lane in Lane::ALL {
            let mut per_class = serde_json::Map::new();
            for class in Class::ALL {
                let mut per_client = serde_json::Map::new();
                for (c, cl) in self.clients.iter().enumerate() {
                    let n = st.queues[lane.idx()][class.idx()][c].len();
                    if n > 0 {
                        per_client.insert(cl.name.clone(), json!(n));
                    }
                }
                per_class.insert(class.name().into(), Value::Object(per_client));
            }
            queues.insert(lane.name().into(), Value::Object(per_class));
        }
        let mut waits = serde_json::Map::new();
        for class in Class::ALL {
            let mut per_client = serde_json::Map::new();
            for (c, cl) in self.clients.iter().enumerate() {
                if let Some(w) = st.waits.get(&(class.idx(), c)) {
                    let mut v: Vec<u64> = w.iter().copied().collect();
                    v.sort_unstable();
                    let pct = |p: f64| -> u64 {
                        let rank = ((p / 100.0) * v.len() as f64).ceil() as usize;
                        v[rank.clamp(1, v.len()) - 1]
                    };
                    per_client.insert(
                        cl.name.clone(),
                        json!({"p50": pct(50.0), "p90": pct(90.0), "n": v.len()}),
                    );
                }
            }
            waits.insert(class.name().into(), Value::Object(per_client));
        }
        let mut gpu_groups = serde_json::Map::new();
        for (gname, gs) in &st.gpu_groups {
            let group_backends: Vec<usize> = self
                .cfg
                .backends
                .iter()
                .enumerate()
                .filter(|(_, cb)| cb.gpu_group.as_deref() == Some(gname.as_str()))
                .map(|(i, _)| i)
                .collect();
            let any_loaded = group_backends
                .iter()
                .any(|&i| !st.backends[i].loaded.is_empty());
            let any_queued = Lane::ALL.iter().any(|l| {
                Class::ALL.iter().any(|cl| {
                    st.queues[l.idx()][cl.idx()].iter().any(|dq| {
                        dq.iter().any(|j| {
                            group_backends
                                .iter()
                                .any(|&i| self.cfg.backends[i].models.contains_key(&j.model))
                        })
                    })
                })
            });
            let idle = gs.active_count == 0 && !any_loaded && !any_queued;
            let active_backend = gs.active_backend.map(|i| self.cfg.backends[i].name.clone());
            gpu_groups.insert(
                gname.clone(),
                json!({
                    "idle": idle,
                    "activeBackend": active_backend,
                    "inFlight": gs.active_count,
                    "modelsLoaded": any_loaded,
                    "preemptions": gs.preemptions,
                    "lastPreemptAt": gs.last_preempt_at,
                }),
            );
        }
        let c = &st.counters;
        json!({
            "backends": backends,
            "gpuGroups": gpu_groups,
            "queues": queues,
            "waitsMs": waits,
            "counters": {
                "admitted": c.admitted,
                "completed": c.completed,
                "cancelled": c.cancelled,
                "deadline503": c.deadline503,
                "queueFull429": c.queue_full429,
                "guard413": c.guard413,
                "notPinned404": c.not_pinned404,
                "upstream502": c.upstream502,
                "preempted503": c.preempted503,
                "strippedOptions": c.stripped_options,
            },
            "draining": st.draining,
            "now": now_iso(),
        })
    }
}

/// Held by the handler while its request waits. Dropping it (the client went away) removes the
/// request from the line. After admission it finds nothing and does nothing.
pub struct QueueGuard {
    shared: Arc<Shared>,
    id: u64,
    lane: Lane,
    class: Class,
    client: usize,
}

impl Drop for QueueGuard {
    fn drop(&mut self) {
        self.shared
            .cancel_queued(self.id, self.lane, self.class, self.client);
    }
}

/// A place on a backend. Everything is given back when it drops, however the task ends.
pub struct Slot {
    shared: Arc<Shared>,
    job_id: u64,
    pub backend: usize,
    lane: Lane,
    class: Class,
    long: bool,
    prefill_open: bool,
}

impl Slot {
    /// The first upstream line arrived: prefill is over, the backend may take the next long prompt.
    pub fn prefill_done(&mut self) {
        if !self.prefill_open {
            return;
        }
        self.prefill_open = false;
        let mut st = self.shared.lock();
        let bs = &mut st.backends[self.backend];
        if self.long {
            bs.long_in_prefill = false;
        } else {
            bs.short_in_prefill = bs.short_in_prefill.saturating_sub(1);
        }
        self.shared.pump_locked(&mut st);
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        let mut st = self.shared.lock();
        st.active_cancels.remove(&self.job_id);
        let bs = &mut st.backends[self.backend];
        match self.lane {
            Lane::Chat => {
                bs.in_flight = bs.in_flight.saturating_sub(1);
                if self.class == Class::Interactive {
                    bs.interactive_in_flight = bs.interactive_in_flight.saturating_sub(1);
                }
                if self.prefill_open {
                    if self.long {
                        bs.long_in_prefill = false;
                    } else {
                        bs.short_in_prefill = bs.short_in_prefill.saturating_sub(1);
                    }
                }
            }
            Lane::Embed => bs.embed_in_flight = bs.embed_in_flight.saturating_sub(1),
        }
        if let Some(g) = &self.shared.cfg.backends[self.backend].gpu_group {
            if let Some(gs) = st.gpu_groups.get_mut(g) {
                gs.active_count = gs.active_count.saturating_sub(1);
                if gs.active_count == 0 {
                    gs.active_backend = None;
                    gs.external_may_hold = true;
                }
            }
        }
        st.running = st.running.saturating_sub(1);
        self.shared.pump_locked(&mut st);
    }
}

pub fn model_known(shared: &Shared, name: &str) -> Option<String> {
    let n = normalize_model(name);
    shared.pinned.contains_key(&n).then_some(n)
}
