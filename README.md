<p align="center">
  <img src="assets/pascal-hero.svg" alt="Pascal" width="600">
</p>

<p align="center">
  <strong>Precision-first AI code review — run locally, deploy anywhere</strong>
</p>

<p align="center">
  <a href="https://github.com/dooodledad/Pascal"><img src="https://img.shields.io/github/license/dooodledad/Pascal" alt="License"></a>
</p>

---

**Pascal** is an open-source AI code review agent that runs on your infrastructure — hooked to your local model (Ollama, vLLM, llama.cpp) or any BYOK provider (OpenRouter, NVIDIA NIM, Nous). It posts review comments directly to GitHub PRs via a GitHub App, with a precision-first approach that minimizes noise while catching real issues.

## Try it in one command

Review any public GitHub PR from your terminal. You need [uv](https://docs.astral.sh/uv/); there is no clone, API key or GitHub App, and nothing is posted to the PR.

```bash
uvx --from git+https://github.com/dooodledad/Pascal pascal review https://github.com/OWNER/REPO/pull/NUMBER
```

```
Reviewing dooodledad/Pascal#2756: "fix: answer @pascal review when the head already has a job" (2 file(s))
Sending this diff to: kilo (kilo-auto/free)
This can take a few minutes.
Summary: When an explicit @pascal review command targets a head that already has a review job, the worker now posts an in-thread reply instead of silently no-oping. Blocked or failed heads still use the existing resurrection path, and dry-run consumes the command without posting.
Merge risk: low

No findings.
```

**Where the diff goes:** the command makes one run through your configured [model routes](#model-routing) and names them before sending anything. With no keys set, that is Kilo's free gateway, which picks the model and can be slow or unavailable. If no route works, the command fails.

To use your own provider, export its key first (for example `OPENROUTER_API_KEY`). To use only a local model, export `REVIEW_BASE_URL=http://localhost:8080/v1`, `REVIEW_API_KEY=local` and `REVIEW_MODEL=<served model>`.

Run it without a URL inside a git repository to review your local changes. See [Local CLI](#local-cli-pre-push-review) for more options. To review every PR automatically, continue with the setup below.

## Why Pascal?

| Feature | Pascal |
|---------|--------|
| **Local-first** | Run on your GPU via `http://localhost:8080/v1` — zero API costs. Local is primary when pinned (`REVIEW_MODEL=auto` or your local model id); the keyless Kilo route and any configured cloud fallbacks stay in the chain and receive the diff if the local route fails. For strict no-egress, pin the single-route `REVIEW_BASE_URL` hatch (see Local Model Setup) |
| **BYOK** | Bring your own keys: OpenRouter, NVIDIA, Nous |
| **GitHub native** | Real GitHub App — posts inline comments, respects your repo permissions |
| **Precision gates** | Confidence thresholds, category-aware filtering, spend caps per review |
| **Deploy anywhere** | Single Docker image: `docker run -e ... pascal` — webhook server + worker in one container |
| **Open source** | MIT licensed — audit, extend, self-host |

## Run it on your repos

### 1. Prerequisites
- Python 3.12 (tested in CI; newer 3.x is not covered)
- A GitHub App with **Pull requests: Read & Write**, **Contents: Read**, **Commit statuses: Read & Write**, **Issues: Read & Write**, **Webhooks: Active**
- A local model server (Ollama, vLLM, llama.cpp) on `http://localhost:8080/v1` **or** an API key for a remote provider

### 2. Install
```bash
git clone https://github.com/dooodledad/Pascal.git
cd Pascal
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 3. Configure `.env`
```bash
# Required for GitHub delivery
GITHUB_APP_ID=123456
GITHUB_APP_PRIVATE_KEY_PATH=/path/to/private-key.pem
GITHUB_WEBHOOK_SECRET=your-webhook-secret
REVIEW_MAX_REVIEW_COST_USD=0.50
REVIEW_MAX_COMPLETION_TOKENS=2048

# Local model (Ollama, vLLM, llama.cpp on port 8080)
LOCAL_API_KEY=your-local-key
REVIEW_MODEL=auto          # or pin a specific model id

# Remote providers (pick one or more)
OPENROUTER_API_KEY=sk-or-...
CROWLLM_API_KEY=...
# NVIDIA_API_KEY=...  (route commented out)
# NOUS_API_KEY=...  (route commented out)
```

### 4. Run the Webhook Server
```bash
unset PYTHONPATH
python -m delivery.server
# Listens on http://127.0.0.1:8765/github/webhook
```

### 5. Run the Worker (separate terminal)
```bash
unset PYTHONPATH
python -m delivery.worker --once   # process one job and exit
# or omit --once to poll continuously; run N review jobs in parallel with:
python -m delivery.worker --concurrency 4
# or set REVIEW_WORKER_CONCURRENCY=4 in .env
```

### 6. Deploy with Docker (one command)
```bash
docker build -t pascal .
# The key must already be saved here (see GitHub App Setup): Docker creates
# a directory in place of a missing file.
test -f "$HOME/.config/pascal/private-key.pem"
mkdir -p "$HOME/.config/pascal/data"
docker run -d --restart unless-stopped \
  --user "$(id -u):$(id -g)" \
  --cap-drop=ALL \
  --security-opt=no-new-privileges \
  --read-only \
  --tmpfs /tmp \
  --add-host=host.docker.internal:host-gateway \
  -e GITHUB_APP_ID=123456 \
  -e GITHUB_APP_PRIVATE_KEY_PATH=/app/private-key.pem \
  -e GITHUB_WEBHOOK_SECRET=your-webhook-secret \
  -e REVIEW_MAX_REVIEW_COST_USD=0.50 \
  -e REVIEW_MAX_COMPLETION_TOKENS=2048 \
  -e LOCAL_API_KEY=your-local-key \
  -e REVIEW_MODEL=auto \
  -e REVIEW_LOCAL_BASE_URL=http://host.docker.internal:8080/v1 \
  -v "$HOME/.config/pascal/private-key.pem:/app/private-key.pem:ro" \
  -v "$HOME/.config/pascal/data:/app/data" \
  -p 127.0.0.1:8765:8765 \
  pascal
```

The image runs as the unprivileged `pascal` user (uid 10001) by default.
A bind-mounted private key keeps its host uid and mode, so a correctly
hardened `chmod 600` key owned by your host user is **not** readable by
uid 10001. `--user "$(id -u):$(id -g)"` runs the container as your host
user (making the 0600 key readable) and the host-owned data directory
keeps `/app/data` writable for the SQLite ledger — do **not** `chmod 644`
the key. (If you prefer the image's default uid 10001, make the mounted
key and data path readable/writable by that uid instead, e.g. via
`chown 10001:10001` on the host.)

`--add-host=host.docker.internal:host-gateway` maps `host.docker.internal`
to the host on Linux Docker Engine, where that hostname does not resolve
by default (Docker Desktop on macOS/Windows resolves it automatically,
so the flag is harmless there). Without it a Linux container cannot
reach the host model via `REVIEW_LOCAL_BASE_URL=http://host.docker.internal:8080/v1`.

The example also applies standard container hardening: it drops all
Linux capabilities (`--cap-drop=ALL`), blocks privilege escalation
(`--security-opt=no-new-privileges`), runs a read-only root filesystem
with only `data/` (the volume) and `/tmp` writable, and publishes the
port to host loopback only, matching the co-located
TLS reverse-proxy topology documented below; widen to `-p 8765:8765`
only when the proxy is not co-located.

## GitHub App Setup (detailed)

To have a fully working end-to-end review system, create and configure a GitHub App:

### 1. Create the GitHub App
1. Go to **Settings → Developer settings → GitHub Apps → New GitHub App**
2. **GitHub App name**: e.g., `pascal-code-review` (must be unique)
3. **Homepage URL**: your repo URL (e.g., `https://github.com/dooodledad/Pascal`)
4. **Webhook**: Active ✓
   - **Webhook URL**: `https://<your-domain>/github/webhook` (or use ngrok for local testing: `https://<ngrok-id>.ngrok.io/github/webhook`)
   - **Webhook secret**: generate a random string (store in `.env` as `GITHUB_WEBHOOK_SECRET`)
5. **Permissions** (Repository permissions):
   - **Pull requests**: Read & write
   - **Contents**: Read
   - **Commit statuses**: Read & write (posts the `pascal/review` pending/success/failure status on each PR head; without it, status feedback is skipped and reviews still post)
   - **Issues**: Read & write (for `@pascal` / `@pascal-review` review / explain replies)
   - **Metadata**: Read (auto-granted)
6. **Subscribe to events** (Repository events):
   - **Pull request** ✓
   - **Issue comment** ✓ + **Pull request review comment** ✓ (for `@pascal` / `@pascal-review` review / explain `<n>` commands; bot comments are ignored so Pascal never triggers itself)
7. **Where can this GitHub App be installed?**: Any account (or specific org)
8. Click **Create GitHub App**

### 2. Generate Private Key
1. After creation, scroll to **Private keys** → **Generate a private key**
2. Save the `.pem` file securely (e.g., `~/.config/pascal/private-key.pem`)
3. Set path in `.env`: `GITHUB_APP_PRIVATE_KEY_PATH=/path/to/private-key.pem`

### 3. Install the App
1. In the GitHub App settings, go to **Install App**
2. Choose the account/org and repositories where Pascal should review PRs
3. Note the **Installation ID** (shown in URL after install: `.../installations/<ID>`) — not needed in config but useful for debugging

### 4. Configure Webhook Secret
- The secret you set in step 1 must match `GITHUB_WEBHOOK_SECRET` in your `.env`
- Used to verify `X-Hub-Signature-256` on every webhook payload

### 5. Local Testing with ngrok
```bash
# Terminal 1: start ngrok tunnel to your local server
ngrok http 8765

# Terminal 2: run the webhook server
unset PYTHONPATH
python -m delivery.server
# Listens on http://127.0.0.1:8765/github/webhook
```
- Copy the ngrok HTTPS URL (e.g., `https://abc123.ngrok.io`) and update the GitHub App's **Webhook URL** to `https://abc123.ngrok.io/github/webhook`

### 6. Verify End-to-End
1. Open a PR in a repo where the app is installed
2. Watch the webhook server logs: you should see `webhook ... queued job=...`
2. Run the worker: `python -m delivery.worker --once`
3. Check the PR: Pascal posts a review (live by default; set `REVIEW_DRY_RUN=true` for dry-run)

### Dry-run vs Live Mode
- **Live** (default): posts inline comments (or APPROVE on clean PRs) when `REVIEW_DRY_RUN` is unset/false
- **Dry-run**: set `REVIEW_DRY_RUN=true` in `.env` → fetches PR, reviews, stores result, **does not post** to GitHub

### Webhook Events Handled
| Event | Action | Description |
|-------|--------|-------------|
| `pull_request` | opened, reopened, synchronize, ready_for_review | Queues a review |
| `issue_comment` | created, edited | `@pascal review` / `@pascal explain <n>` commands |
| `pull_request_review_comment` | created, edited | `@pascal review` / `@pascal explain <n>` commands |

Comment commands also answer the deployment's bot-login alias — `@<slug> review` / `@<slug> explain <n>`, default `@pascal-review` (`PASCAL_APP_SLUG`) — as well as the plain `@pascal` mention.

### Production Deployment Checklist
- [ ] GitHub App created with correct permissions
- Run `python -m scripts.redeliver` from cron (more often than every 3 days): GitHub does not redeliver failed deliveries itself, so events lost during a restart/deploy would otherwise never be reviewed (#1237).
- [ ] Private key stored securely (not in repo)
- [ ] Webhook URL points to production server (HTTPS)
- [ ] Webhook secret matches `.env`
- [ ] `REVIEW_DRY_RUN=false` for live reviews
- [ ] Server runs behind reverse proxy (nginx/Traefik) with TLS
- [ ] Worker runs continuously under a supervisor (see "Keeping the worker alive" below) — bare `python -m delivery.worker` in a terminal is not supervision
- [ ] Monitoring: watch `delivery.sqlite3` size, worker logs, and `worker_alive` on `/api/status`

### Keeping the worker alive (#568)

A dead worker stalls the queue silently — webhooks keep arriving and
`/healthz` stays green because it only probes the server. Two layers
close that gap:

- **Observability (always on):** every worker tick writes a heartbeat
  row to `delivery.sqlite3` (`worker_heartbeats`). `/api/status`
  (secret-gated) reports `worker_alive`, `worker_last_seen_age_s`, and
  `worker_last_seen_at`. A heartbeat older than 60s reads
  `worker_alive: false` — alert on that. An idle live worker keeps
  ticking, so there is no false positive on an empty queue.
- **Concurrency:** one worker process can run several review jobs in
  parallel via `REVIEW_WORKER_CONCURRENCY=N` (or `--concurrency N`,
  1–64). Each slot is an independent worker loop claiming atomic jobs
  from the shared ledger; use enough slots to cover upstream latency
  and your provider's rate limits.
- **Supervision (act on death):**
  - *Container:* the entrypoint now supervises **both** children — whichever
    exits first tears the container down with that child's exit code, so
    the restart policy can act. Run with an explicit policy, e.g.
    `docker run --restart unless-stopped ...` (or compose
    `restart: unless-stopped`). Avoid `restart: always` — a permanent
    config error would crash-loop forever.
  - *Local (non-Docker):* run server and worker under a supervisor instead
    of bare terminals — e.g. a macOS launchd `LaunchAgent` with
    `KeepAlive` + `RunAtLoad` + `ThrottleInterval` for each, or
    `systemd` units on Linux. Both processes should restart on exit;
    neither should restart-loop on a config error (`start limit` /
    `ThrottleInterval` are your backoff).

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        GitHub Webhook                            │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                   delivery/server (HTTP)                         │
│   • Verifies X-Hub-Signature-256                                 │
│   • Durable queue (SQLite)                                       │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                   delivery/worker (queue consumer)               │
│   • Leases jobs, enforces budget                                 │
│   • Fetches PR via GitHub App                                    │
│   • Calls engine.reviewer                                        │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                        engine/                                   │
│   • Routes to provider (OpenRouter, local, NVIDIA, Nous, ...)   │
│   • Precision gate (confidence, category thresholds)            │
│   • Spend attestation per review                                 │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                      GitHub Review API                           │
│   • Posts inline comments (live by default; dry-run opt-in)      │
└─────────────────────────────────────────────────────────────────┘
```

Each review call returns an object envelope: a short PR summary (written at
the top of the review body) plus the findings. Findings that fix on a single
added line carry a GitHub `suggestion` block you can apply in one click.

Prompt diffs are capped at **400 lines per file** and **1500 lines in
total** (plus per-line/per-patch character budgets). When any file's patch
is cut short, Pascal **never posts an APPROVE**: a clean truncated review
ends as "no postable findings" with a `Pascal review partial, too large to
read in full: <path>` commit status, and the cut paths are recorded on the
stored result and logged. Push a smaller diff (or split the PR) to get an
approval.

## Model Routing

Pascal uses a **route chain** — each entry in `engine/config.py:ROUTES` defines a provider endpoint, model(s), and the environment variable that must be set for the route to be active. A keyed route without its key is **skipped entirely** (never invented, never billed); the keyless Kilo route (`""` key) is always in the chain, no key required. The local route is not in `ROUTES`: it is built on demand from `LOCAL_API_KEY` + `REVIEW_LOCAL_BASE_URL` (default `http://localhost:8080/v1`), because an operator-hosted endpoint (Ollama/vLLM/llama.cpp) names its own models, which are deliberately outside the Hermes set.

```python
(
    RouteSpec(
        "openrouter",
        "https://openrouter.ai/api/v1",
        ["z-ai/glm-5.3:free"],
        "OPENROUTER_API_KEY",
    ),
)  # ERNIE commented out
(
    RouteSpec(
        "crowllm", "https://crowllm.com/v1", "muse-ember-1-1:free", "CROWLLM_API_KEY"
    ),
)  # fallback after OpenRouter, before local
(
    RouteSpec("kilo", "https://ai-gateway.kilo.ai/api/v1", "kilo-auto/free", ""),
)  # keyless fallback after CrowLLM, before local
# RouteSpec("nvidia", "https://integrate.api.nvidia.com/v1", "z-ai/glm-5.3-flash", "NVIDIA_API_KEY"),
# local: LOCAL_API_KEY + REVIEW_LOCAL_BASE_URL, REVIEW_MODEL names the served model (or "auto")
```

**Selection priority:**
1. `REVIEW_BASE_URL` + `REVIEW_API_KEY` → explicit single route (experiment hatch); no `REVIEW_MODEL` → inherits the endpoint's ROUTES candidate (chain head off-table)
2. `REVIEW_MODEL` → matches any model id inside a route, promotes that route; an id outside the Hermes set resolves to the local route when `LOCAL_API_KEY` is set (`REVIEW_MODEL=auto` selects it)
3. Default → first keyed route in chain order off `ROUTES`, falling back to the keyless Kilo route — always in the chain, no key required (the budgeted webhook worker skips Kilo and CrowLLM, because neither has a verified price bound) — before the local route (the local route alone is never the default as shipped: with no keys set the chain is Kilo alone)

**Cost guardrail:** `REVIEW_MAX_BLENDED_RATE` (default $0.30/Mtok) — routes whose worst (dearest) serveable row for a provider exceeds this refuse and fall through: a `provider.only` pin selects the upstream, not the row/quantization, so each provider is priced at its worst serveable row. Only enforced where a pricing catalog exists (OpenRouter).

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `REVIEW_MODEL` | — | Pin a model id from the route chain |
| `REVIEW_BASE_URL` | — | Explicit route override (experiment hatch) |
| `REVIEW_API_KEY` | — | Key for explicit route |
| `REVIEW_MIN_CONFIDENCE` | 0.7 | Gate threshold (0–1) |
| `REVIEW_CATEGORY_THRESHOLDS` | — | Per-category confidence thresholds as JSON, e.g. `{"style": 0.3, "correctness": 0.5}`; unset uses the global `REVIEW_MIN_CONFIDENCE` for every category. Keys ignore case and outer whitespace; duplicate spellings take the higher threshold |
| `REVIEW_ALLOW_NITS` | false | Allow nit-picking comments |
| `REVIEW_REPO_CONTEXT` | false | Fetch surrounding source of changed files (contents API, head SHA) as prompt context |
| `OPENROUTER_API_KEY` | — | Key for the OpenRouter route (primary in the chain) |
| `CROWLLM_API_KEY` | — | Key for the CrowLLM route (`muse-ember-1-1:free`, fallback after OpenRouter, before local |
| *(none)* | — | Kilo (`https://ai-gateway.kilo.ai/api/v1`, `kilo-auto/free`) needs no key — keyless fallback after CrowLLM, before local |
| `NVIDIA_API_KEY` | — | Key for the NVIDIA route (`z-ai/glm-5.3-flash`) — route commented out in `engine/config.py:ROUTES` |
| `LOCAL_API_KEY` | — | Any non-empty string enabling the local route (see Local Model Setup) |
| `REVIEW_LOCAL_BASE_URL` | http://localhost:8080/v1 | Local route endpoint (Ollama/vLLM/llama.cpp) |
| `REVIEW_LOCAL_FALLBACK` | 1 | Keep the local route as a trailing fallback after the cloud chain; `0`/`false`/`off`/`no` disables it (local then only via an explicit pin) |
| `REVIEW_LOCAL_RETRY` | 1 | Enable exponential retry on the local route (0/false/off/no sends once) |
| `REVIEW_LOCAL_RETRY_ATTEMPTS` | 5 | Attempt count for local route retries (1–20) |
| `REVIEW_VERIFY` | false | Adversarial verification pass over findings (separate model call per review) |
| `REVIEW_VERIFY_EXEC_CMD` | — | Optional operator check command run in an ephemeral workspace during verification; output is evidence only, never auto-approval. NOT a security sandbox (runs with worker UID + network) — enable only for trusted repos (env-only, never repo config) |
| `REVIEW_PROMPT_VERSION` | v6 (engine); v16 (worker/CLI) | Prompt version to run (`v6`, `v7`, `v8`, `v9`, `v10`, `v11`, `v12`, `v14`, `v15`, `v16`); the worker stamps the queued job's version and the local CLI defaults to the worker prompt |
| `REVIEW_PASS_MODE` | single | `single` \| `per_file` \| `checklist` \| `experts` (specialist deep mode: correctness/security/performance passes, findings must be agreed by ≥2 specialists) |
| `REVIEW_EXPERT_CATEGORIES` | correctness,security,performance | Specialists for `experts` mode (comma list of known specialists: correctness/security/performance/style/documentation/maintainability). Unknown or duplicate entries are dropped; fewer than two valid entries falls back to the default correctness,security,performance trio because the agreement gate needs at least two specialists to pass a finding |
| `REVIEW_MAX_BLENDED_RATE` | 0.3 | $/Mtok cap (OpenRouter only) |
| `REVIEW_BATCH_WAIT_S` | 1800 | Batch timeout seconds |
| `REVIEW_TIMEOUT_S` | 1200 | Per-request timeout in seconds (maximum 86400) |
| `REVIEW_REASONING` | — | Reasoning effort forwarded to providers that accept it (`low` \| `medium` \| `high` \| `none`; unset = provider default) |
| `REVIEW_MAX_REVIEW_COST_USD` | — | Hard cap per review (worker) |
| `REVIEW_MAX_COMPLETION_TOKENS` | — | Max output tokens (worker) |
| `REVIEW_WORKER_CONCURRENCY` | 1 | Parallel review jobs per worker process (1–64); each worker claims an independent job, primary runs reconcile sweep |
| `GITHUB_WEBHOOK_HOST` | 127.0.0.1 | Webhook bind address |
| `GITHUB_WEBHOOK_PORT` | 8765 | Webhook port |
| `REVIEW_DELIVERY_DB` | data/delivery.sqlite3 | SQLite ledger path |
| `REVIEW_CACHE_DIR` | data/cache | On-disk response cache directory |
| `REVIEW_CACHE_MAX_FILES` | 1000 | Response-cache prune cap (oldest evicted on write) |
| `REVIEW_CACHE_MAX_AGE_DAYS` | 30 | Response-cache prune age (entries older than this are deleted on write) |
| `GITHUB_APP_ID` | — | GitHub App id (worker, required on the GitHub platform) |
| `GITHUB_APP_PRIVATE_KEY_PATH` | — | Path to the GitHub App private key (worker) |
| `GITHUB_WEBHOOK_SECRET` | — | Webhook signing secret (server refuses to start without it) |
| `PASCAL_ALLOWED_INSTALLATIONS` | — | Comma-separated installation ids the server will act for. Unset = all (pre-existing behavior); set = default-deny, so a public App installed by another account cannot queue reviews on this deployment |
| `PASCAL_APP_SLUG` | pascal-review | GitHub App slug of this deployment's bot (its login is `<slug>[bot]`). Lets `@<slug> review` comments queue commands; unset = the deployed default `pascal-review`, set-but-malformed fails closed to the plain `@pascal` mention only |
| `PASCAL_PLATFORM` | github | Delivery platform: `github` \| `gitlab` (must match on server and worker) |
| `GITLAB_TOKEN` | — | GitLab API token (required when `PASCAL_PLATFORM=gitlab`) |
| `GITLAB_API_URL` | https://gitlab.com/api/v4 | GitLab API base URL |
| `TERM_GRACE_S` | 10 | Container entrypoint SIGTERM→SIGKILL grace in seconds (Docker only, process-env only: pass `docker run -e TERM_GRACE_S=...` — the entrypoint never reads `.env`; valid range 0–3600, invalid, above-3600, or 5+-digit values such as `00060` fall back to 10) |
| `PYTHON` | python | Interpreter binary the container entrypoint uses for both server and worker (Docker only, process-env only: pass `docker run -e PYTHON=...` — the entrypoint never reads `.env`) |
| `REVIEW_DRY_RUN` | false | `true` = review and store but never post; unset/false posts live (fail-closed parse) |
| `REVIEW_REVIEW_BODY` | Pascal approves this change 🐶 | Message on the APPROVE (LGTM) review Pascal posts when a PR has no findings |
| `REVIEW_COMMENT_BODY` | Pascal at your service 🐶 | Message on COMMENT reviews Pascal posts when it finds issues |
| `REVIEW_RETENTION_DAYS` | — | Ledger retention age in days for the hourly sweep; unset or non-positive disables, invalid or non-finite values abort at worker start |
| `REVIEW_RECONCILE_INTERVAL_S` | 300 | Seconds between missed-webhook reconciliation sweeps; `0` disables the sweep (strict webhook-only behavior), negative/invalid/non-finite values abort at worker start |
| `REVIEW_REDO_INTERVAL_S` | 1800 | Seconds between scheduled redo sweeps that re-check open PRs whose review never posted (failed, blocked, or completed without a posted review) and enqueue a bounded fresh review (runs on the reconciliation pass, so disabled when `REVIEW_RECONCILE_INTERVAL_S=0`); `0` disables redos, negative/invalid/non-finite values abort at worker start |

### Dashboard UI

The delivery server serves a small dashboard at `http://127.0.0.1:8765/` showing the job pipeline (queued/processing/failed counts), the active model/provider route chain, and recent review history with comments. Data APIs (`/api/status`, `/api/history`) require the `X-Pascal-Secret` header with your `GITHUB_WEBHOOK_SECRET` (the page's secret field). The backup-model picker persists `REVIEW_MODEL` to `.env` — restart the server/worker to apply it (settings resolve at process start; a real process env var still wins over `.env`). For aggregate delivery metrics (per-repo reviews/findings-by-severity/cost over time), run `python -m scripts.report` (JSON by default, `--format csv`, `--since-days N`) — a read-only report over the ledger, no dashboard numbers are stored separately.

### GitLab mode (experimental)

Set `PASCAL_PLATFORM=gitlab` on both the server and the worker to run the same pipeline against GitLab instead of GitHub: merge-request webhook intake, MR diffs as changed files, discussions as inline comments, commit statuses via the GitLab statuses API. Configure the GitLab project webhook with the same URL path as GitHub — `https://<your-domain>/github/webhook` (there is no `/gitlab/webhook`; that path returns 404, the server dispatches GitLab payloads on `/github/webhook` when `PASCAL_PLATFORM=gitlab`) — and set the webhook's secret token equal to `GITHUB_WEBHOOK_SECRET` (sent as `X-Gitlab-Token` and verified on every request). Auth is a single API token (`GITLAB_TOKEN`, `PRIVATE-TOKEN` header) against `GITLAB_API_URL` (default `https://gitlab.com/api/v4`). v1 limits: `@pascal` comment commands and reaction-feedback polling are not yet wired for GitLab events, and review posting is marker-note-first then best-effort discussions (a failed discussion is logged and skipped; the marker note drives crash recovery).

### Per-repo config & rules (`.pascal/`)

A repository can override review behavior without touching the server env:

```toml
# .pascal/review.toml
min_confidence = 0.85        # 0..1 gate threshold (overrides REVIEW_MIN_CONFIDENCE)
allow_nits = true
skip_paths = ["generated/**", "*.lock"]   # changed files matching these globs are not reviewed
                                            # (platforms withhold diffs for very large files: such a PR is
                                            # blocked naming the file, unless the path is skipped here)
skip_labels = ["skip-review"]              # PRs with this label are not reviewed...
always_review_labels = ["must-review"]     # ...unless this label is also present (wins)
max_comments = 10            # cap posted findings (blockers kept first)
context_files = ["@file:openapi.yaml"]  # in-repo contract files fetched at the base SHA as untrusted prompt context (8k chars total; no external network)
linked_repos = ["owner/sibling"]       # also search these repos for call sites of symbols this diff defines (code-search context, capped)
```

Note: cross-repo code search works on GitLab, but GitHub's code-search endpoint
does not accept minted GitHub App installation tokens (no grantable app
permission), so `linked_repos` is currently unavailable on GitHub — Pascal logs
a warning once per linked repo per job when the configured search fails and
continues the review without that context.

Plain-language rules live in `.pascal/rules/*.md` (markdown body = rule text; optional frontmatter `paths: [...]` globs + `severity:`). `AGENTS.md`, `CLAUDE.md`, and `.cursorrules` at the repo root are auto-detected as always-applicable rules. Rules are injected into the prompt as untrusted data under a total size budget (8k chars).

Config and rules are read from the PR's **base** branch head, not the PR head — so a PR cannot weaken its own review by editing `.pascal/` in the same PR; changes take effect once merged. Repeated findings in posted reviews can be mined into *draft* rules with `python -m scripts.draft_rules` (clusters same path+title across posted history; drafts are written to `./draft-rules/` for human review/import — never auto-enabled).

### Linked-issue context

When a PR title/body references an issue (`Closes #123`, `Fixes #1, #2`, `Refs #7`), Pascal fetches those issues (title/body/state, capped at 5 issues / 8k chars total) and injects them into the prompt as untrusted context, so findings can be checked against the stated intent. Missing or inaccessible issues are silently skipped.

👍/👎 reactions on posted findings are recorded per finding (path + title) and aggregated per repo: findings reviewers repeatedly confirm or refute (≥3 reactions) re-enter later prompts as a capped feedback-memory window (`confirmed-useful` / `often-refuted`). Memory is prompt calibration only — it never changes model routing, budgets, or the precision gate. On re-review (each push), prior findings whose code changed since the last review and that are not raised again are listed as "Addressed in <sha>" in the review body, so fixed findings get a visible close-out signal (full GraphQL thread resolution is a follow-on).

**Reaction feedback is untrusted, adversarial input.** GitHub's aggregate reaction counts include every account able to react — on a public repo that includes the PR author and any sockpuppet accounts — and the finding title is model-generated. A motivated actor can therefore plant reactions on one PR to steer the prompt memory on later PRs (prompt-integrity/calibration poisoning). Treat feedback memory strictly as best-effort calibration, never as a trusted or security-relevant signal; public-repo operators who consider this surface unacceptable should restrict Pascal to trusted/private repos (the polling is best-effort and never required for a review to run).

### Local CLI (pre-push review)

Review a git diff before opening a PR — same engine/gate as the worker, against your env-configured model (local models included):

```bash
python -m scripts.review                  # working tree vs HEAD
python -m scripts.review --staged         # staged changes only
python -m scripts.review --base main      # main...HEAD (this branch's commits)
python -m scripts.review --fail-on major  # exit 1 on major/blocker findings (CI-gateable)
python -m scripts.review --prompt-only    # compact one-line JSON for agent fix loops
python -m scripts.review --fix            # apply suggestion blocks locally + re-review (bounded: --max-fix-iterations, default 2, hard max 5; optional --check-command feeds failures into the next round)
```

`--fix` is local-only: it edits your working tree, never pushes or merges — commit the result yourself when the loop converges.

## Local Model Setup

Any OpenAI-compatible server on `http://localhost:8080/v1` works:

- **Ollama**: `ollama serve` (runs on 11434; use `OLLAMA_HOST=127.0.0.1:8080 ollama serve` for port 8080)
- **vLLM**: `vllm serve <model> --port 8080`
- **llama.cpp**: `./server -m model.gguf --port 8080`

Set `LOCAL_API_KEY` in `.env` (any non-empty string) and `REVIEW_MODEL=auto`. In Docker, use `REVIEW_LOCAL_BASE_URL=http://host.docker.internal:8080/v1` (with `LOCAL_API_KEY` + `REVIEW_MODEL=auto`) to reach the host model — on Linux Docker Engine, also pass `--add-host=host.docker.internal:host-gateway` so that hostname resolves (see Step 6); `REVIEW_BASE_URL` is the separate experiment hatch and never sends `LOCAL_API_KEY`.

Pinning `REVIEW_MODEL=auto` makes the local route primary, but the keyless Kilo route (and any other configured cloud routes) remain fallbacks and receive the diff if the local model errors. Unpinned (`LOCAL_API_KEY` without `REVIEW_MODEL`), the chain puts keyed routes and keyless Kilo before local, so code can leave the machine on the first attempt. For strict no-egress, use `REVIEW_BASE_URL` to pin a single route to your local server (e.g. `REVIEW_BASE_URL=http://localhost:8080/v1`, `REVIEW_API_KEY=local`, `REVIEW_MODEL=<served model>`): the hatch disables the fallback chain entirely.

> **Breaking change:** the $0 local bound — which applies to every `local`-provider route in budgeted mode, both the regular `LOCAL_API_KEY` route (`REVIEW_LOCAL_BASE_URL`) and the `REVIEW_BASE_URL` hatch — is now limited to `localhost`, loopback IPs (`127.0.0.1` / `::1`), and `host.docker.internal` over HTTP or HTTPS. Private/LAN IPs (`10.x`, `192.168.x`, `172.16`–`31.x`) and dot-less service names (such as a Docker Compose `ollama` hostname) are no longer assumed free: a local route pointed at one is refused as unpriceable in budgeted mode rather than charged at $0, because such addresses may reach paid gateways. Operators who pointed `REVIEW_LOCAL_BASE_URL` or a `REVIEW_BASE_URL` hatch at a LAN inference server or a Compose service name should change it to a recognized loopback address where reachable (e.g. `http://host.docker.internal:8080/v1` for a host-side model), or choose a supported priced provider route.

## Development

```bash
# Install dev deps (pytest/ruff live in requirements-dev.txt; the
# runtime image installs requirements.txt only)
pip install -r requirements-dev.txt

# Run tests
unset PYTHONPATH
.venv/bin/python -m pytest -q

# Run a single review against a local PR record
.venv/bin/python -m scripts.simple_review <pr.jsonl>
```

## Project Structure

```
pascal/
├── engine/           # Core review pipeline
│   ├── config.py     # Routes, settings, env loading
│   ├── client.py     # Provider routing, spend attestation
│   ├── reviewer.py   # Prompt → model → gate → comments
│   ├── prompt.py     # System prompts (v6, v11, v14, v15...)
│   └── providers.py  # OpenRouter catalog, pricing, pins
├── delivery/         # GitHub App webhook + worker
│   ├── server.py     # HTTP webhook ingress
│   ├── worker.py     # Queue consumer, dry-run review
│   ├── github.py     # GitHub App auth, PR fetch, review post
│   ├── gitlab.py     # GitLab MR/issue client, webhook handling
│   ├── webhook.py    # Authenticated GitHub pull-request webhook intake
│   ├── adapter_common.py # Input checks shared by the GitHub and GitLab clients
│   ├── platform.py   # Platform (GitHub/GitLab) dispatch selected by PASCAL_PLATFORM
│   ├── review_payload.py # Validate findings against changed lines before review creation
│   ├── store.py      # SQLite queue, leases, spend ledger
│   └── entrypoint.sh # Docker: server (bg) + worker (bg), shell-supervised
├── scripts/          # Operator + local CLIs
│   ├── pascal.py     # The installed `pascal` command
│   ├── pr_source.py  # Anonymous, read-only fetch of a public GitHub PR
│   ├── review.py     # Public PR and local pre-push review CLI (same engine/gate as the worker)
│   ├── simple_review.py # One-off local review runner against a pr.jsonl record
│   ├── report.py     # Aggregate delivery metrics from the ledger (JSON/CSV)
│   ├── draft_rules.py # Propose draft rule files from repeated findings (draft-rules/)
│   └── redeliver.py  # Re-enqueue missed/closed webhook deliveries
└── tests/            # Unit + integration tests
```

## Contributing

1. Fork → branch → PR
2. All changes pass `/review` loop (independent reviewer, zero findings)
3. Tests green: `pytest -q`
4. No secrets committed (`.env` is gitignored)

## License

MIT — see [LICENSE](LICENSE).

## Community

- **Issues**: [GitHub Issues](https://github.com/dooodledad/Pascal/issues)
- **Discussions**: [GitHub Discussions](https://github.com/dooodledad/Pascal/discussions)

---

<p align="center">
  Built with precision. Deployed with confidence.
</p>