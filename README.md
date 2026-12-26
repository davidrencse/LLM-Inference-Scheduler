# LLM Inference Scheduler

A cache-aware, SLO-driven request router and scheduler for replicated LLM serving on [vLLM](https://github.com/vllm-project/vllm).

It sits between clients and a small pool of identical vLLM replicas and decides **which replica gets each request, and when**. vLLM keeps control of everything inside a replica: batching, chunked prefill, KV-cache allocation and token generation.

The project asks one research question:

> Does adaptive, cache-aware and workload-aware routing increase the number of requests that meet *all* their latency targets, compared with strong baselines on the same hardware?

**Status:** working research prototype. The control plane is tested against mock engines and a real vLLM 0.33.0 engine. The policy comparison below is **simulation only**, and no real-GPU speedup is claimed.

## Contents

- [Why this exists](#why-this-exists)
- [Features](#features)
- [Research background](#research-background)
- [System architecture](#system-architecture)
- [System design](#system-design)
- [Routing policies](#routing-policies)
- [Quick start](#quick-start)
- [Running with vLLM](#running-with-vllm)
- [Configuration](#configuration)
- [HTTP API](#http-api)
- [Observability](#observability)
- [Simulation and benchmarks](#simulation-and-benchmarks)
- [Results](#results)
- [Testing](#testing)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [References](#references)

## Why this exists

Ordinary load balancing works poorly for LLM serving:

- **Requests differ hugely in cost.** A 50-token chat turn and a 5,000-token document are not one "connection" each.
- **Replicas have state.** A replica that already holds a prompt's prefix in its KV cache can skip most of the prefill work.
- **Those two facts conflict.** Always chasing the cache overloads popular replicas. Always balancing load throws the cache away.
- **One latency number is not enough.** Users feel both the time to first token (TTFT) and the time per output token (TPOT), and a request that misses either has failed them.

The optimization target is therefore **goodput**: requests per second that meet their TTFT target, TPOT target and deadline together. Rejected, expired, cancelled and failed requests all count against it.

## Features

- OpenAI-style streaming chat endpoint with per-tenant API keys
- Eight interchangeable routing policies, from round-robin to joint-SLO feasibility
- Weighted fair queueing across tenants, charged by estimated GPU work
- Prefix-cache awareness from bounded hints, or from vLLM's own cache events
- Latency and output-length prediction fitted from recorded traces
- Strict request accounting: capacity is released only on evidence that work has stopped
- Worker isolation, draining, restart and fencing
- Deterministic simulator that runs the **same scheduler code** as the live gateway
- Benchmark protocol with separate training, validation and test seeds
- Prometheus metrics, a Grafana dashboard and privacy-safe traces

## Research background

This is not a reproduction of a single paper. It combines ideas from several, and the combination and its evaluation are this project's own.

| Paper | What it contributes here | How this project differs |
|---|---|---|
| **Preble** (Srivatsa et al., 2024) | The closest relative: scheduling that weighs prefix reuse against load balance across replicas | The `hybrid` policy addresses the same trade-off with a much simpler rule. It is not a Preble reimplementation |
| **DistServe** (Zhong et al., 2024) | Goodput under joint TTFT and TPOT targets, and the highest sustainable request rate as a metric | Only the metrics are adopted. Prefill and decode are not split across GPUs here |
| **Fairness in Serving LLMs** (Sheng et al., 2024) | Fairness measured in token cost, with a work-conserving scheduler | Uses deficit round robin across replicas, so the paper's fairness bound does not carry over |
| **Vidur** (Agrawal et al., 2024) | Simulating inference and validating predictions on held-out data | The simulator here is a functional model and is not calibrated to a GPU |
| **PagedAttention / vLLM** (Kwon et al., 2023) | The serving engine and its block-based KV cache | Used as the backend, unmodified |

## System architecture

```mermaid
flowchart TD
    C[Clients] <-->|HTTP and SSE| G[API gateway]
    G --> A[Validate, tokenize, hash prefix]
    A --> Q[Bounded per-tenant queues]
    Q --> S[Scheduler core: single owner]
    P[Routing policy] <--> S
    X[Prefix index and predictors] --> S
    S -->|Lease and dispatch| W1[Replica adapter A]
    S -->|Lease and dispatch| W2[Replica adapter B]
    W1 <--> E1[Shim + vLLM + GPU]
    W2 <--> E2[Shim + vLLM + GPU]
    W1 -->|Tokens and outcomes| G
    W2 -->|Tokens and outcomes| G
    E1 -.->|Health, metrics, cache events| S
    E2 -.->|Health, metrics, cache events| S
    S -.-> M[Prometheus metrics and traces]
```

The gateway, queues, scheduler and adapters are modules in **one process**. There is no database, message broker or distributed consensus. Each vLLM engine is its own process.

### Components

| Component | Responsibility | Code |
|---|---|---|
| Gateway | Authentication, validation, bounded bodies, SSE relay | `src/scheduler/api` |
| Analyzer | Chat template, tokenization and prefix hashing in a bounded thread pool | `api/analyzer.py` |
| Admission | Tenant quotas and deficit round robin | `src/scheduler/admission` |
| Scheduler core | Sole owner of queues, leases and dispatch decisions | `core/scheduler.py` |
| Supervisor | Worker health, isolation and recovery | `core/supervisor.py` |
| Ledger | Authoritative record of outstanding work | `core/ledger.py` |
| Policies | Pure functions that pick a replica | `src/scheduler/policies` |
| Prediction | Latency surfaces and output-length estimates | `src/scheduler/prediction` |
| Cache | Prefix keys, residency hints and exact residency | `src/scheduler/cache` |
| Workers | vLLM adapter, worker-side shim and process control | `src/scheduler/workers` |

### Life of a request

```mermaid
sequenceDiagram
    participant C as Client
    participant G as Gateway
    participant S as Scheduler core
    participant W as Shim + vLLM
    C->>G: POST /v1/chat/completions
    G->>G: Authenticate, validate, tokenize, hash
    G->>S: Submit
    S->>S: Quota checks, then enqueue
    S->>S: Fair queue picks a request, policy picks a replica
    S->>S: Reserve lease and charge tenant
    S->>S: Final deadline and cancellation check
    S->>W: Dispatch token ids
    W-->>G: Token stream
    G-->>C: 200 and SSE chunks
    W-->>S: Finished, with token usage
    S->>S: Release lease once, correct the charge
```

The HTTP status is not sent until the first token or the final outcome is known. A request that fails early gets a real error code instead of a broken `200`.

## System design

### A pure core with a single owner

`SchedulerCore` is synchronous and performs no I/O. The caller passes in the current time and events, and the core returns *effects* such as "dispatch this" or "cancel that".

- No `await` can fall between checking capacity and reserving it, so concurrent arrivals cannot oversubscribe a replica.
- The simulator and the live gateway run identical scheduling code.
- State transitions can be tested exhaustively with generated event sequences.

### Request states

```mermaid
stateDiagram-v2
    [*] --> RECEIVED
    RECEIVED --> VALIDATED
    RECEIVED --> REJECTED
    VALIDATED --> QUEUED
    VALIDATED --> REJECTED
    QUEUED --> RESERVED
    RESERVED --> DISPATCHING
    RESERVED --> QUEUED: provably unsent
    DISPATCHING --> QUEUED: provably unsent
    DISPATCHING --> RUNNING
    RUNNING --> STREAMING
    STREAMING --> COMPLETED
```

Any active state can also end as `FAILED`, `CANCELLED` or `EXPIRED`.

### Leases: never guess that work has stopped

Dispatching a request creates a **lease** on a replica. The client's view and the lease are tracked separately: a client can time out while its GPU work is still running, and that capacity stays reserved until there is proof it ended.

| What happened | What the scheduler does |
|---|---|
| Connection refused, so nothing was sent | Refund and retry as a new attempt |
| Normal finish | Release once, then correct the estimated charge |
| Cancellation confirmed by the worker | Release |
| Connection dropped partway | Keep the lease, fail the client, isolate the worker, **never replay** |
| Late or duplicate event | Ignore, using tombstones and incarnation numbers |

### Worker-side shim

vLLM's public API cannot confirm that one particular request has stopped. A small standard-library ASGI middleware, loaded with vLLM's `--middleware` flag, adds that evidence:

- **Confirmed cancellation.** It stops the handler, aborts the request by id, then waits for a round trip through the engine core. In vLLM 0.33.0, aborts and that call share one FIFO queue, so the reply proves the abort was processed.
- **Fencing.** Every dispatch carries an incarnation number, and older ones are refused. A restarted scheduler cannot collide with its predecessor's work.
- **Poisoning.** Cancelling a request that has not arrived yet guarantees it can never run.
- **Exclusive ingress.** Inference calls without scheduler identity and the shared token are rejected.

### Worker recovery

```mermaid
stateDiagram-v2
    [*] --> DRAINING: startup
    READY --> SUSPECT: stale telemetry or failed connection
    SUSPECT --> READY: fresh samples
    READY --> ISOLATED: ambiguous request
    SUSPECT --> ISOLATED: silent too long
    ISOLATED --> SUSPECT: every request accounted for
    ISOLATED --> DRAINING: could not account for all
    DRAINING --> READY: proven empty
    DRAINING --> RESTARTING: no proof in time
    RESTARTING --> READY: old process proven dead
    RESTARTING --> OFFLINE: cannot prove it
    OFFLINE --> DRAINING: operator action
```

A worker only returns to service after proof that it holds no old work. Every step has a time budget. `OFFLINE` requires an operator, because reusing that capacity could double-book a GPU.

### Fair queueing

Each tenant has a bounded FIFO queue. Weighted deficit round robin divides service by **estimated work**, not request count:

```text
work = prefill_tokens + 8 * output_tokens
```

- The charge is made at dispatch and corrected when the real token counts are known.
- Credit and debt are both bounded.
- If a request fits on a replica but its tenant lacks credit, logical rounds are advanced immediately. Capacity never sits idle just because of bookkeeping.
- Tenants whose next request does not fit anywhere are skipped without spinning.

### Prefix-cache awareness

Prompts are split into 16-token blocks and hashed in a chain, so equal keys imply an equal prefix. Keys are HMACs scoped to the trust group, model and tokenizer, which means raw prompts are never stored and tenants do not share cache unless configured to. vLLM receives a matching `cache_salt`, isolating the engine's own cache too.

Residency comes from one of two sources:

1. **Hints (default).** A bounded index of what each replica recently processed. Confidence decays with age and is calibrated against the cached-token counts vLLM reports.
2. **Exact events (optional).** A subscriber follows vLLM's block stored and removed events. A gap in sequence numbers drops back to hints until the state has been resynchronized.

The engine must recompute the final prompt token, so a prompt of `p` tokens can reuse at most `B * floor((p - 1) / B)` tokens for block size `B`. This boundary was verified on vLLM 0.33.0.

### Prediction

- **Latency.** TTFT and TPOT are fitted as non-negative linear functions of uncached tokens, outstanding prefill and active requests, with error reported on held-out data.
- **Cache uncertainty.** Hit and miss are predicted separately and then blended. Predicting once from an "average hit" would be wrong wherever the model is nonlinear.
- **Output length.** A frozen per-class quantile learned from past traffic. Cancelled and timed-out requests are treated as censored, not as short outputs.

### Bounded everything

Bodies, queues, leases, stream buffers, prefix index, tokenizer backlog, traces and tombstones all have limits. A slow client is given a small buffer and a write timeout, after which its request is cancelled.

## Routing policies

Every policy sees the same eligible replicas and the same features.

| Policy | Rule |
|---|---|
| `random` | Seeded random choice |
| `round_robin` | Rotate through replicas |
| `shortest_queue` | Fewest running and waiting requests |
| `least_work` | Least outstanding estimated work |
| `longest_prefix` | Longest cached prefix, then least work |
| `hybrid` | Longest cached prefix among replicas close to the least loaded (**default**) |
| `weighted` | Weighted sum of predicted latency and SLO violations |
| `joint_feasibility` | Prefer replicas predicted to meet every target, then lowest latency |

`joint_feasibility` computes, for each replica:

```text
L = TTFT / TTFT_budget + TPOT / TPOT_budget
V = max(0, TTFT / TTFT_budget - 1)
  + max(0, TPOT / TPOT_budget - 1)
  + max(0, completion / time_remaining - 1)

if any replica is predicted to meet every target:
    choose the smallest L among those
else:
    choose the smallest V
```

Example with a 1 s TTFT budget and a 50 ms TPOT budget:

| Replica | TTFT | TPOT | L | Meets both? |
|---|---:|---:|---:|---|
| A | 200 ms | 55 ms | 1.30 | No |
| B | 900 ms | 45 ms | 1.80 | Yes |

A plain latency score picks A, which breaks the TPOT target. Feasibility-first picks B.

## Quick start

No GPU is needed. The gateway starts two mock engines itself.

Requirements: Python 3.11 to 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/davidrencse/LLM-Inference-Scheduler
cd LLM-Inference-Scheduler
uv sync
```

Set the secrets (use your own values):

```bash
export SCHED_SHIM_TOKEN=change-me-shim
export SCHED_PREFIX_SECRET=change-me-at-least-16-bytes
export TENANT_A_KEY=key-a TENANT_B_KEY=key-b
export ADMIN_TOKEN=admin BENCH_TOKEN=bench
```

In PowerShell, use `$env:SCHED_SHIM_TOKEN = "change-me-shim"` and so on.

Start the gateway:

```bash
uv run python -m scheduler deploy/gateway.local.yaml
```

Send a request:

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer key-a" \
  -H "Content-Type: application/json" \
  -d '{"model": "mock", "stream": true, "max_completion_tokens": 8,
       "messages": [{"role": "user", "content": "Hello there"}]}'
```

## Running with vLLM

The adapter is tested against **vLLM 0.33.0**. The gateway refuses to route to a different version or model from the one configured.

1. Start each replica with the shim. `PYTHONPATH` must point to this repository's `src`.

   ```bash
   export PYTHONPATH="$PWD/src" SCHED_SHIM_TOKEN=change-me-shim
   MODEL_PATH=/path/to/model MODEL_NAME=qwen2.5-0.5b PORT=8101 bash deploy/vllm_worker.sh
   ```

2. Copy `deploy/gateway.gpu.yaml` and set the model, tokenizer directory and replica URLs.
3. Start the gateway with that file.

Notes:

- Keep `--api-server-count 1`, because the shim tracks requests inside one process.
- Set `KV_EVENTS_PORT` for the worker, and `events_endpoint` and `replay_endpoint` for the replica, to use exact cache events. The event port listens on all interfaces, so keep it on a private network.
- Without the shim, a worker can only be recovered by restarting it, which requires the gateway to own the process through `command`.

Docker Compose files for the mock and GPU setups are in `deploy/`. They have been checked as valid YAML but not yet built or run.

## Configuration

One YAML file, validated at startup. Unknown keys are rejected. Secrets are read from environment variables that the file names.

| Section | Purpose |
|---|---|
| `model` | Name, revision, tokenizer, engine version, context limit, block size |
| `slo_classes` | `ttft`, `tpot` and `deadline` in seconds |
| `tenants` | API key, weight, quotas, trust group, allowed SLO classes |
| `replicas` | URL, shim use, optional start command, cache event endpoints |
| `policy` | Policy name and parameters |
| `prediction` | Fitted profile, length table, online updates |
| `cache` | Enable, TTL and size of the prefix index |
| `server` | Body limit, tokenizer threads, trace file |
| `scheduler`, `runtime` | Overrides for `core/config.py` and `RuntimeConfig` |

Common scheduler settings:

| Setting | Default | Meaning |
|---|---:|---|
| `max_outstanding` | 32 | Requests in flight per replica |
| `max_queued` | 1024 | Requests queued in total |
| `quantum` | 500 | Work credit per fair-queue round |
| `max_attempts` | 3 | Attempts for provably unsent requests |
| `telemetry_stale` | 1.5 s | Age at which metrics block new work |
| `cancel_budget` | 5 s | Time allowed to confirm a cancellation |
| `drain_budget` | 30 s | Time allowed to prove a worker is empty |

## HTTP API

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Streaming chat |
| `GET /healthz` | Process is alive |
| `GET /readyz` | At least one replica is ready |
| `GET /metrics` | Prometheus metrics |
| `GET /admin/workers` | Worker states (admin token) |
| `POST /admin/workers/{id}/recover` | Recover an offline worker (admin token) |

Supported request fields: `model`, `messages`, `max_completion_tokens` or `max_tokens`, `temperature`, `top_p`, `stop`, `seed`, `stream_options.include_usage`, and `stream`, which must be `true`. Anything unsupported is rejected instead of silently ignored. Clients may select an allowed latency class with the `X-SLO-Class` header.

| Status | Meaning |
|---:|---|
| 400 / 413 | Invalid request / body too large |
| 401 / 403 | Bad API key / not permitted |
| 429 | Tenant quota reached |
| 502 | Engine failure |
| 503 | Overloaded, or no recoverable replica |
| 504 | Deadline passed before the first token |

After streaming has begun, errors arrive as an in-band `error` event and `[DONE]` is not sent.

## Observability

`/metrics` covers request outcomes, rejections, queue wait, engine TTFT, decision time, leases, worker states and cache reuse. Labels never contain request ids, tenant names or prompts. A Grafana dashboard is in `deploy/grafana/scheduler.json`.

Optional JSONL traces record timings, token counts, predictions and outcomes, with keyed hashes in place of identities. They are also the input for fitting latency profiles.

## Simulation and benchmarks

The simulator models continuous batching, chunked prefill, prefix-cache eviction and preemption in virtual time. Its timings are invented, not measured.

```bash
uv run python -m benchmarks sim benchmarks/configs/sim.yaml --out results/sim
uv run python -m benchmarks.overhead
```

The protocol:

1. **Train** latency and length predictors on training seeds.
2. **Validate** to tune the baselines and choose the strongest one for each load level.
3. **Test** on unseen seeds, with parameters frozen.
4. **Ablate** individual features and measure fairness.

Every policy sees identical arrivals. Load is open-loop, so a slow system cannot hide by receiving fewer requests. Results are paired by seed with bootstrap confidence intervals.

For real engines, `benchmarks live` runs the same comparison through a separate gateway process, and `benchmarks fit` builds a profile from traces. See `benchmarks/configs/live.yaml`.

## Results

> These numbers come from the simulator. They test scheduling logic and say nothing about real GPU performance.

Setup: 4 simulated replicas, 4 workloads, 6 request rates, 6 test seeds.

### Requests meeting every target, near saturation (19 req/s)

| Workload | round_robin | longest_prefix | hybrid | weighted | joint_feasibility |
|---|---:|---:|---:|---:|---:|
| No shared prefixes | 10.6% | 10.7% | 10.7% | 11.2% | 11.2% |
| Skewed prefixes | 0.1% | 84.9% | 77.9% | 98.0% | 98.0% |
| Hot prefix, bursty | 45.9% | 44.1% | 52.6% | 58.2% | 57.6% |
| Shifting prefixes | 0.1% | 57.5% | 55.0% | 69.6% | 69.6% |

### Highest tested rate with at least 95% of requests meeting every target (req/s)

| Workload | round_robin | hybrid | weighted | joint_feasibility |
|---|---:|---:|---:|---:|
| No shared prefixes | 10 | 14 | 14 | 14 |
| Skewed prefixes | 10 | 16 | 19 | 19 |
| Hot prefix, bursty | 10 | 10 | 14 | 14 |
| Shifting prefixes | 10 | 16 | 16 | 16 |

### What this shows

- **Cache awareness matters most.** With shared prefixes, policies that ignore the cache collapse well before the others.
- **Latency prediction helps near saturation.** Both predictive policies beat `hybrid` there. At low load all of them are effectively tied.
- **Feasibility-first added almost nothing over the weighted score.** The two usually chose the same replica. This is a null result for the project's main idea.
- **The 10% goodput target was mostly missed.** It was met in 2 of 10 stressed cases against the baseline chosen on validation, and `weighted` did just as well in both.
- **Fairness held.** Backlogged tenants received service within 1% of their configured weights.
- **Decisions are cheap.** The 99th percentile stayed under 1 ms with 32 replicas, measured on a desktop CPU against a 2 ms goal.

### Verified on a real engine

These are correctness checks on vLLM 0.33.0 with Qwen2.5-0.5B-Instruct on one RTX 3060, not performance results: tokenizer and chat-template parity, streamed token counts against reported usage, the prefix-block boundary, cache isolation between trust groups, confirmed cancellation under races, and fencing of late requests. Exact cache events were checked against vLLM's own publisher class, but not yet with a running engine.

## Testing

```bash
uv run pytest
uv run ruff check .
uv run mypy
```

| Suite | Covers |
|---|---|
| `tests/unit` | Queueing, policies, cache, prediction, core, benchmark arithmetic |
| `tests/properties` | Random event sequences checked against conservation rules |
| `tests/integration` | Gateway over real HTTP, simulator, cache event stream |
| `tests/fault` | Dropped streams, killed processes, slow clients, scheduler restart |
| `tests/contract` | Behavior of a live vLLM engine |

The contract tests are skipped unless an engine is available:

```bash
VLLM_URL=http://127.0.0.1:8101 VLLM_TOKENIZER=/path/to/model \
VLLM_SHIM_TOKEN=change-me-shim uv run pytest tests/contract
```

## Repository layout

```text
src/scheduler/
  api/             HTTP gateway, schemas, streaming, tokenization
  core/            scheduler core, supervisor, ledger, asyncio runtime
  admission/       quotas and deficit round robin
  policies/        baseline and adaptive routing
  prediction/      latency profiles, output lengths, cost model
  cache/           prefix keys, hints, exact residency
  workers/         vLLM adapter, shim, process control, cache events
  observability/   metrics and traces
sim/               virtual-time cluster and mock vLLM server
workloads/         workload generators and result records
benchmarks/        experiment protocol, live runner, analysis
deploy/            Compose files, example configs, dashboard
tests/             unit, property, integration, fault, contract
```

## Limitations

- **No real performance evidence yet.** That needs at least two replicas on separate GPUs.
- **Single scheduler process.** Restarting it ends every open stream. There is no high availability.
- **One model per deployment**, on identical replicas. Text only, streaming only.
- **Predicted feasibility is a local guess.** Taking the last good slot for one request can hurt another.
- **Fairness is measured in estimated work**, not actual GPU time.
- **Not security audited.** Run it behind TLS, and keep engine ports private.

Not implemented: autoscaling, disaggregated prefill and decode, KV transfer between replicas, tool calling, multimodal input, and a GPU-calibrated simulator.

## References

1. V. Srivatsa, Z. He, R. Abhyankar, D. Li, Y. Zhang. *Preble: Efficient Distributed Prompt Scheduling for LLM Serving.* 2024. [arXiv:2407.00023](https://arxiv.org/abs/2407.00023)
2. Y. Zhong et al. *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving.* 2024. [arXiv:2401.09670](https://arxiv.org/abs/2401.09670)
3. Y. Sheng et al. *Fairness in Serving Large Language Models.* 2024. [arXiv:2401.00588](https://arxiv.org/abs/2401.00588)
4. A. Agrawal et al. *Vidur: A Large-Scale Simulation Framework For LLM Inference.* 2024. [arXiv:2405.05465](https://arxiv.org/abs/2405.05465)
5. W. Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
6. vLLM documentation. [docs.vllm.ai](https://docs.vllm.ai)
