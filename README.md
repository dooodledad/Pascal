# Review-Agent

Precision-first AI code review spike. Reviews merged PRs of
`alexyaoyang/Olympus` (the spx-forecaster repo) against the human reviewer
findings documented in PR #44, and iterates until the bar in
`reports/iteration-log.md` is met.

## Run

```bash
unset PYTHONPATH
.venv/bin/python -m ingest.pull_requests --repo alexyaoyang/Olympus --prs 39,40,41,44
.venv/bin/python -m eval.run --change "baseline"
```

## Model routing

The engine only calls providers from the Hermes set — `ROUTES` in
`engine/config.py` mirrors `~/.hermes/config.yaml` (main model +
`fallback_providers`, same order). Each route needs its key in the project
`.env` (`NOUS_API_KEY` / `NVIDIA_API_KEY` / `OPENROUTER_API_KEY`); a route
without a key is skipped, never invented, and a run with no keyed route fails
fast instead of billing an accidental provider. `REVIEW_MODEL` pins the
primary to any id **inside** that set (an outside id is refused); the rest of
the keyed chain stays behind it as fallback, tried in order on failure, each
answer cached under its own model. `REVIEW_BASE_URL` + `REVIEW_API_KEY` is
the explicit single-route escape hatch for one-off experiments.

A route may instead carry a **list of models — and, for OpenRouter, a
restricted list of upstream providers — as one chain position**:

```python
RouteSpec("openrouter", "https://openrouter.ai/api/v1",
          ["z-ai/glm-5.3", "deepseek-ai/deepseek-v4.1-flash"],
          "OPENROUTER_API_KEY", ("StreamLake", "Sail Research")),
```

Per call, the engine prices every candidate from the live endpoints
catalog (each model's cheapest eligible endpoint) and sends the RPC to
the **cheapest** model+provider pair — equal prices break on the
endpoint's reported latency (lower wins), then throughput (higher wins);
unreported metadata ranks last, and a full tie keeps the configured
order. The answer is cached under the model that produced it. The
provider allowlist binds both the ranking and the per-RPC pin —
best-effort, like every other catalog-dependent policy: a call that
runs unpinned (an unreachable or empty catalog, a group with no
eligible endpoint, or a `:free` winner, which is never pinned) rides
OpenRouter's default routing and can land on an upstream the route did
not name. Lists on routers without a pricing catalog (NVIDIA, Nous, …)
resolve to ordered single-model fallbacks. A failed or empty catalog
degrades to the group's first model, unpinned — availability beats
optimality. Before any ranking, the
response cache is swept across the whole group: an already-paid answer
under any member bills $0 and is served as-is, so a price flip reuses it
instead of re-billing the corpus, and an over-cap winner never strands a
free cached answer behind it.

A **`:batch` ref** (e.g. `anthropic/claude-haiku-5.5:batch`) is served by
OpenRouter's asynchronous Batch API at ~50% of the per-token rate — the
sync endpoint 404s those refs (verified live). When a `:batch` ref wins
the price ranking, the engine submits it as a one-request batch, polls
until it completes or `REVIEW_BATCH_WAIT_S` (default 1800s) expires, and
files the answer into the same response cache — the transition is purely
price-driven per call: standard winner → sync RPC, batch winner → batch
pipeline. An expired batch behaves like a slow route (the chain answers
with the next standard route) and its claim is kept; reconcile at the
next `chat()` entry — or `python -m engine.batch`, cron-able — files the
answer when it lands, and the member sweep serves it at $0 ever after.
**Never two submissions for one request**: the batch ledger
(`data/batch/`) claims each cache key once with an atomic O_EXCL create;
an open claim is adopted and polled, never resubmitted; a claim whose
submission's fate is unknown (crash window — the batch list API cannot
find it) permanently blocks batch for that one key rather than risking a
repeat, and the error names the claim file for a deliberate operator
reset. A failed batch or per-request failure clears the claim (one retry
allowed); purged results (410) keep it (the batch billed). The cap
gates submissions identically — an over-cap batch is never submitted —
and a pinned batch is submitted with `provider.allow_fallbacks: false`,
so it runs on the provider whose price won the ranking (without it, a
capacity rejection would silently bill the next cheapest provider's
price). Typical batch latency is minutes (a one-request haiku batch
completed in ~4.7 min live); OpenRouter's window is 24h.

`REVIEW_MAX_BLENDED_RATE` (default `0.3`, in **$ per million tokens**,
blended 50/50 prompt/completion) is the cost guardrail: when the catalog
is readable and even the cheapest eligible candidate is priced above the
cap, the route refuses (`OverBudgetError`) and the chain falls through —
a known over-cap price is never billed, mirroring the keyless-run
refusal. An unmeasurable price (unreachable catalog, no eligible
endpoint) never blocks a call. Only routes with a pricing catalog
(OpenRouter) can be checked; the others are never consulted. Cache hits
are exempt: serving an already-paid answer bills nothing and is not
discarded for today's price.

OpenRouter routes are additionally pinned to the **cheapest provider**
for the model, chosen from the live catalog
(`GET /models/{id}/endpoints`, blended 50/50 prompt/completion rate,
cached 1h) via the request's `provider` field with
`allow_fallbacks: false` — OpenRouter's own default routing does not
pick the cheapest provider, and a `:floor` model slug only pins
quantization, not the provider. Candidates must be healthy (`status`
0 — the cheapest endpoint for the benchmark model is currently
disrupted) and have stated capacity that fits the prompt at a 90%
margin; ineligible candidates fall through to the next cheapest, and a
catalog with no eligible endpoint (or an unreachable catalog) leaves
the call unpinned — best-effort cost control, never a failed review.
`:free` models are never pinned — they are already zero-rated.

## GitHub delivery (code-only, dry-run)

`delivery.server` authenticates signed pull-request webhooks and stores
jobs in SQLite. `delivery.worker` polls that durable queue separately; run
the listener and worker in separate terminals. The listener binds to
`127.0.0.1` by default and is not a public deployment.
Start the listener with:

```bash
unset PYTHONPATH
.venv/bin/python -m delivery.server
```

Start one worker pass (or omit `--once` to poll) in another terminal:

```bash
unset PYTHONPATH
.venv/bin/python -m delivery.worker --once
```

The worker requires `GITHUB_APP_ID`, `GITHUB_APP_PRIVATE_KEY_PATH`,
`REVIEW_MAX_REVIEW_COST_USD`, and `REVIEW_MAX_COMPLETION_TOKENS`, plus a
keyed model route. Without `--once` it polls every five seconds when idle.
Its CLI is hard-wired to dry-run: it fetches the current PR, reviews only
the queued head, validates comments against added lines, and stores the
result and spend attestation without posting a GitHub review. The adapter's
comment-only POST path is exercised with mocks; no CLI switch enables it.

Delivery model calls require a pinned OpenRouter provider, complete prices
and prompt-capacity bounds, and a token-limit parameter advertised across
all eligible provider variants (`max_completion_tokens` or `max_tokens`). An
explicit completion-token maximum and a positive per-review budget are also
required. The durable reservation precedes the HTTP send;
SDK retries and redirects are disabled, actual cost is reconciled from the
generation record, and ambiguous sends retain their reservation. Batch
routes are refused in this path until their spend can be settled. A missing
bound refuses the model call rather than using the legacy best-effort routing
fallback.

The rollout is still blocked: both Week-2 arms missed the strong-set 0.809
precision bar, and exhaustive blind adjudication is incomplete. Do not expose
the webhook publicly or enable live posting until those quality gates and the
separate operator approvals pass. Tests use local SQLite and mocked GitHub/
model transports; they do not post reviews or issue billed model calls.

Benchmark aggregates are mechanical matcher agreement only; they are not
adjudicated precision or recall. A controlled arm requires a SHA-pinned
manifest, a single provider, a per-PR limit, and a durable SQLite experiment
cap shared across arms. Pair-audit matcher-positive outputs separately from
the blind adjudication of unmatched outputs. `eval.store gates` reports the
Week-3.5 interim bars; `eval.store goals` on the canonical complete full-
population manifest evaluates the final 0.90 precision, 0.15 corpus-recall,
and <10% blind-noise goals. Passing the interim gates is not final-goal closure.

## Layout

- `engine/` — prompt → model → precision gate → comments
- `ingest/` — gh CLI → data/prs.jsonl
- `eval/` — ground truth (PR #44), matching, metrics, the bar

## Test Review System

This is a test to verify the review system leaves comments.
