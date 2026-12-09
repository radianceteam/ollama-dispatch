# ollama-dispatch

**A priority queue in front of Ollama.** Several apps share one model server: urgent requests
go first, one app's long prompt doesn't freeze the others, and no request can reload or
overflow the model. The API is Ollama's own. Apps change the URL and add a key.

[![CI](https://github.com/radianceteam/ollama-dispatch/actions/workflows/ci.yml/badge.svg)](https://github.com/radianceteam/ollama-dispatch/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/radianceteam/ollama-dispatch?sort=semver)](https://github.com/radianceteam/ollama-dispatch/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust 1.82+](https://img.shields.io/badge/rust-1.82%2B-orange?logo=rust)](Cargo.toml)
[![Docker](https://img.shields.io/badge/docker-ghcr.io-2496ED?logo=docker&logoColor=white)](https://github.com/radianceteam/ollama-dispatch/pkgs/container/ollama-dispatch)

## Why

Ollama runs requests in parallel, but a long prompt's prefill holds the other slots. Measured on
a CPU server with a 35B MoE model:

| A short request (282 tokens) | Took |
|---|---|
| alone | 3 s |
| 3 s after a 12k-token prompt started | 42 s |

ollama-dispatch decides who goes first, so this happens only when nothing smarter is possible.

## Install

```sh
curl -fsSL https://raw.githubusercontent.com/radianceteam/ollama-dispatch/main/install.sh | sh
```

Linux amd64/arm64, one static binary. Or Docker (image ~5 MB):

```sh
docker run -d -p 8080:8080 -v ./etc:/etc/ollama-dispatch:ro ghcr.io/radianceteam/ollama-dispatch
```

## Quick start

```sh
ollama-dispatch new-key my-app        # prints the key and its clients.json entry
```

`config.json`: every other field has a default.

```json
{ "backends": [{ "name": "local", "url": "http://localhost:11434",
                 "models": { "llama3.1:8b": { "context": 8192 } } }] }
```

```sh
ollama-dispatch serve --config config.json --clients clients.json
curl localhost:8080/api/chat -H "Authorization: Bearer $KEY" \
  -d '{"model":"llama3.1:8b","messages":[{"role":"user","content":"Hi"}]}'
```

## API

**Same as Ollama.** Bodies and responses are unchanged, streamed or not:
`/api/chat` `/api/generate` `/api/embed` `/api/tags` `/api/ps` `/api/version`
`/v1/chat/completions` `/v1/embeddings` `/v1/models`.
Management paths (`/api/pull`, `/api/delete`, …) are refused.

**What's new:**

| | |
|---|---|
| `Authorization: Bearer <key>` | Who is asking. Each app has its own key, stored only as a hash. |
| `X-Priority: interactive \| batch` | Someone is waiting, or it can wait. One slot always stays free for `interactive`. |
| `X-Max-Wait: 30` | Don't queue longer than this many seconds. Then `503` + `Retry-After`. |
| `X-Queue-Wait-Ms`, `X-Backend` | In the response: time spent in the queue, and which server answered. |
| `GET /status` | Queues, p50/p90 waits per app, backend health, counters. |
| `413` | The prompt won't fit the model's context. Ollama would silently cut its start. |
| `429` | This app already has too many requests waiting. |

## How it schedules

- `interactive` goes before `batch`. Apps take turns within a class.
- Per backend:
  - one slot is reserved for `interactive`;
  - at most one long prompt is in prefill;
  - a long prompt waits while urgent work is pending, up to `longAgingSeconds`.
- Several backends and hosts work behind one queue. Models are pinned per backend, and the server
  that already has the model loaded is preferred.
- Shared GPUs (`gpuGroups`): a higher-priority backend preempts lower-priority in-flight work
  (unloading Ollama models via `unloadOnYield`) and can yield external non-Ollama containers
  (vLLM, Strata, PyTorch, etc.) via Docker's Unix socket or an HTTP hook before dispatching.
- Options that reload the model (`num_ctx`, `num_thread`, …) are stripped, and `keep_alive` is
  pinned.
- If the client hangs up, the request to Ollama is dropped too.

A prefill that has already started can't be interrupted. For full isolation, give urgent work its
own backend (a second Ollama).

**Reference:** [docs/REFERENCE.md](docs/REFERENCE.md) covers every config field, every error and
how to deploy.

## Credits & license

Built by Radiance Team for [AgentsPodium](https://agentspodium.com) — hosting for AI agents.

The fair-queue idea comes from [ollamaMQ](https://github.com/Chleba/ollamaMQ).
[MIT](LICENSE) © 2026 Radiance Team. Same license as ollamaMQ.
