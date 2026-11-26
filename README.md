# ollama-dispatch

A small HTTP service in front of one or more [Ollama](https://ollama.com) servers.
Apps talk to it exactly as they talk to Ollama (same paths, same bodies). Two things differ:
they present a key, and they may mark a request urgent or background. The dispatcher decides
when each request reaches a model, so one app's long prompt does not freeze everyone else.
It also refuses requests that would break the model server.

What it adds:

- per-client keys (stored as sha256 hashes) and per-client queue limits;
- two priority classes, `interactive` and `batch`, with a slot reserved for interactive work;
- admission control: at most one long prefill per backend, and long prompts yield to
  interactive work until they have waited long enough;
- fair round-robin between clients, no head-of-line blocking across models or backends;
- guards: a context guard (HTTP 413), stripped options that make Ollama reload a model,
  a pinned `keep_alive`, and an allow-list of models and paths;
- cancellation: when a client hangs up, the upstream connection is dropped and Ollama stops computing.

It cannot pre-empt a prefill that has already started. It can only avoid starting a long one
while short urgent work is waiting. For real isolation, give urgent work its own Ollama
(a second backend in the config).

The fair-queue idea comes from [ollamaMQ](https://github.com/Chleba/ollamaMQ); thanks to its
authors.

## Why

Ollama runs requests in parallel slots, but a long prompt's prefill holds the others. We
measured this on a CPU-only server with a 35B mixture-of-experts model and 4 slots:

| A 282-token request | took |
|---|---|
| alone | 2.5–4.3 s |
| arriving 3 s into an 11.9k-token prompt's prefill (40 s) | 42 s |
| arriving during a 25.9k-token prefill (105 s) | 106 s |
| arriving while the long request was already generating | 6.5 s |

Two more surprises cost us real time:
- Ollama silently drops the start of a prompt that does not fit the context.
- One client asking for its own `num_ctx` reloads the model for everyone, and the next client
  with the default reloads it back.

When several apps share one Ollama, somebody has to decide who goes first, refuse what would
break the server, and keep the rest of the API unchanged. That is this service.

v1 is synchronous only (the HTTP request stays open until the answer is done).

## For app developers

Send your Ollama requests to the dispatcher instead, with your key:

```
curl http://dispatcher:8080/api/chat \
  -H "Authorization: Bearer $KEY" \
  -H "X-Priority: interactive" \
  -d '{"model":"llama3.1:8b","messages":[{"role":"user","content":"Hello"}]}'
```

### Request headers

| Header | Meaning |
|---|---|
| `Authorization: Bearer <key>` | Required on every request except `GET /healthz`. |
| `X-Priority: interactive \| batch` | Class of the request. Must be one of the classes your key allows; the default is your key's default class. Use `interactive` for a person waiting, `batch` for everything that can wait. |
| `X-Max-Wait: <seconds>` | How long you accept to wait in the queue. It can only lower the class deadline, never raise it. |

### Endpoints

Queued (Ollama bodies and responses, unchanged, streamed or not):
`POST /api/chat`, `POST /api/generate`, `POST /api/embed`, `POST /api/embeddings`,
`POST /v1/chat/completions` (OpenAI shape, SSE or not), `POST /v1/embeddings`.

Not queued: `GET /api/tags` (the models this dispatcher serves), `GET /api/ps`,
`GET /api/version`, `GET /v1/models`, `GET /status`, `GET /healthz` (no key).

Everything else, including `/api/pull`, `/api/push`, `/api/create`, `/api/delete`,
`/api/copy` and `/api/blobs/*`, answers 403.

### What the dispatcher changes in your request

- In `options` it removes `num_ctx`, `num_batch`, `num_gpu`, `main_gpu`, `num_thread`, `use_mmap`,
  `use_mlock`, `low_vram` and `numa` (they make Ollama reload the model). Do not rely on them.
- It sets `keep_alive` to its own value.
- Everything else passes through unchanged: `format`, `think`, `tools`, `images`, `temperature`,
  `top_p`, `top_k`, `seed`, `num_predict`, `stop`, and so on.
- A model name without a tag means `:latest`. Only the models listed by `GET /api/tags` can be used.

### Response headers

On queued endpoints: `X-Queue-Wait-Ms` (time spent waiting) and `X-Backend` (which backend ran it).

### Errors

On `/api/*` an error is `{"error": "<what to do>"}`. On `/v1/*` it is OpenAI's
`{"error": {"message", "type", "code"}}`.

| Status | Meaning | What to do |
|---|---|---|
| 400 | Bad JSON, no `model`, bad `X-Priority` or `X-Max-Wait`. | Fix the request. |
| 401 | Missing or unknown key. | Send `Authorization: Bearer <key>`. |
| 403 | Your key may not use that class, or the path is not allowed. | Use an allowed class; do not call management paths. |
| 404 | The model is not served here. The message lists the available models. | Use one of them. |
| 413 | Body above `maxBodyBytes`, or the context guard: estimated input plus output does not fit the model's context. The message gives both numbers. | Shorten the input or lower `num_predict` (`max_tokens` on `/v1`). Without the guard Ollama would silently drop the start of the prompt. |
| 429 | You already have `maxQueued` requests waiting. `Retry-After: 10`. | Wait for some to finish. |
| 503 | The queue deadline passed before the request started (`Retry-After: 15`), every backend with that model is down, or the dispatcher is shutting down. | Retry later; mark the request `batch` if it can wait. |
| 502 | The model server failed after the request started (connection lost, time limit). | Retry if it is safe for you to repeat the call. |
| other | Ollama's own status, relayed as is (for example 400 for a bad body). | |

The context guard estimates tokens from characters (digits, Cyrillic and other text use different
ratios) and adds a safety margin (`guardMargin`), so it is approximate. If a stream breaks after it started, the stream ends with an
error line (`{"error": "..."}` on `/api`, a `data: {"error": ...}` event on `/v1`).

### Streaming and non-streaming

The dispatcher always streams from Ollama, so it can see when the prefill is over. If you asked
for no stream, it joins the lines into Ollama's normal single response (content, thinking, tool
calls, stats, `done_reason`, `context`). As in Ollama, a missing `stream` means `true` on `/api`.
On `/v1`, a missing `stream` means `false`.

## For admins

### Install

Binary: download `ollama-dispatch-linux-amd64` or `-arm64` from the releases page, or build with
`cargo build --release`. Docker image (static, runs as a non-root user, about 4 MB):

```
docker run -p 8080:8080 \
  -v /path/to/etc:/etc/ollama-dispatch:ro \
  ghcr.io/radianceteam/ollama-dispatch:latest
```

with `config.json` and `clients.json` in that directory. The service has no public-facing
hardening of its own beyond keys: run it on an internal network, or behind a TLS proxy.

```
ollama-dispatch serve [--config <path>] [--clients <path>]
ollama-dispatch new-key <client>
ollama-dispatch hash-key        # reads a key on stdin, prints its sha256
```

Paths also come from `CONFIG_PATH` and `CLIENTS_PATH` (defaults
`/etc/ollama-dispatch/config.json` and `/etc/ollama-dispatch/clients.json`).
Both files are checked at start; a mistake stops the service with a message.

### Keys

`ollama-dispatch new-key my-app` prints a random key (give it to the client; it is not stored
anywhere) and a ready `clients.json` entry holding its sha256. The clients file holds hashes only.

`examples/clients.json`:

| Field | Meaning |
|---|---|
| `name` | Shown in logs and `/status`. |
| `keySha256` | sha256 of the key, hex. |
| `classes` | Classes the client may use: `interactive`, `batch`. |
| `defaultClass` | Used when `X-Priority` is absent. |
| `maxQueued` | Requests of this client that may wait at once; more get 429. |

### Config

`examples/config.json` shows every field. Key points:

| Field | Meaning |
|---|---|
| `listen` | Port, on all interfaces. |
| `keepAlive` | Pinned into every request (for example `"2h"`). |
| `maxBodyBytes` | Request body limit (413 above). |
| `longPromptTokens` | An estimated input at or above this is a "long" request. |
| `longAgingSeconds` | A long request waiting this long no longer yields to interactive work. |
| `charsPerToken` | Characters per token for the estimate: Cyrillic and other text. Every decimal digit counts as one token, because tokenizers split digits one per token. |
| `guardMargin` | Safety margin (a fraction from 0 to 1, default `0.10`) added to the estimate: the context guard refuses a request when `ceil(est * (1 + guardMargin)) + output > context`. `longPromptTokens` compares the plain estimate. |
| `defaultNumPredict` | Output budget assumed by the context guard when the request sets none. |
| `deadlineSeconds` | How long a request may wait in the queue, per class. |
| `upstreamMaxSeconds` | Limit for one upstream call (prefill and generation together). |
| `drainSeconds` | On SIGTERM, how long running requests may finish. |
| `probeSeconds` | Health and `/api/ps` probe interval, per backend. |

Per backend: `name`, `url` (`http://` or `https://`), `tokenEnv` (name of an environment
variable whose value is sent as `Authorization: Bearer ...`, for remote backends), `maxInFlight`,
`reserveInteractive` (slots that batch requests may not take; must be below `maxInFlight`),
`embedMaxInFlight`, and `models`: the models **pinned** on this backend, each with its `context`
(and `embed: true` for embedding models). A model is only ever sent to a backend that pins it;
anything else is a 404. Make sure the model is already pulled on the backend: the dispatcher
never pulls.

Admission rules, in short: a request goes to a healthy backend that pins its model and has a
free slot (batch requests need a slot beyond the reserved ones). A long request also needs that
no other long prefill is running there, and that no interactive request is running or waiting
for that backend, unless it has aged. The backend that already has the model loaded is preferred.
Clients take turns within a class; interactive goes before batch. The scheduler is event driven;
there is no polling loop.

### Deployment notes

- SIGTERM stops accepting connections, answers queued requests with 503 (`Retry-After: 15`),
  lets running requests finish for up to `drainSeconds`, then exits. Set the pod/container
  termination grace period a little above `drainSeconds`.
- `GET /healthz` needs no key: 200, or 503 while draining. It does not check the backends.
- Run one replica. Queues live in memory.
- A backend that fails a probe, or refuses a connection, is marked unhealthy until its next good
  probe. A request is retried (up to 3 attempts) only if the connection was refused or reset
  before any of the request was sent; never after an answer status, a timeout, or a reset after
  sending.
- Timeouts: connect 10 s, `upstreamMaxSeconds` per call, probes 5 s. Nothing else cuts a
  long-running response. If you put a proxy in front, raise its read timeout above `upstreamMaxSeconds`.

### Metrics and logs

`GET /status` (needs a key) returns, as JSON: per backend health, pinned, loaded and missing models,
in-flight counts and whether a long prefill is running; queue lengths per lane, class and client;
wait percentiles (p50, p90 over the last 200 requests per class and client); counters (admitted,
completed, cancelled, 503 on deadline, 429, 413, 404, 502, and how often each option was
stripped); and `draining`. A pinned model that the backend does not list is shown under `missing`
and is not routed there.

Every finished request writes one JSON line to stdout: `ts, client, class, lane, path, model,
backend, est, promptEvalCount, evalCount, doneReason, waitMs, runMs, status, cancelled`. Compare
`est` with `promptEvalCount` to calibrate `charsPerToken`. Prompts, answers and keys are never
logged. Start-up, health changes, retries and shutdown write short event lines with names only.
(`/healthz` requests are not logged.) A request dropped by its client is logged with
`cancelled: true` and status 499.

## Development

```
cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test
```

The tests run against an in-process mock Ollama; no network or real model is needed.

## License

MIT, Copyright (c) 2026 Radiance Team.
