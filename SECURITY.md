# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| main branch (latest) | ✅ |

## Reporting a Vulnerability

If you discover a security issue, please report it **privately** by emailing
the maintainer at `alexyaoyang@gmail.com` (or open a private security
advisory on GitHub).

Please include:
- A clear description of the issue
- Steps to reproduce (if applicable)
- The potential impact
- Any suggested fix (if you have one)

We aim to acknowledge within 48 hours and provide a fix timeline within one
week. Public disclosure will be coordinated after a fix is released.

## Threat Model & Hardened Boundaries

Pascal is designed with strict trust boundaries. The key invariants (from
[REVIEW.md](REVIEW.md)):

- **Never bill an unchosen provider** — a route whose key env var is unset is
  skipped entirely; `REVIEW_MODEL` outside the flattened model set is refused,
  unless the operator explicitly sets `REVIEW_BASE_URL`/`REVIEW_API_KEY` (and
  optionally `REVIEW_MODEL`), which is the deliberate single-route escape hatch
  that pins an arbitrary route by design
- **The cost cap gates the RPC, not the cache** — a known over-cap blended
  rate refuses the route (`OverBudgetError`); an unmeasurable price degrades
  to an unpinned call (cost control is best-effort only where it cannot
  measure); cached answers bill nothing and are never discarded for today's
  price
- **Delivery's per-review cap is fail-closed and separate** — a budgeted job
  requires complete price/capacity bounds and a token-limit parameter
  advertised across every eligible provider variant. OpenRouter routes must
  resolve to a pinned priced provider; direct routes are admitted only when
  `direct_cost_bounds` has a verified bound for the exact provider, endpoint
  and model (OpenAI's verified price policy, free NVIDIA NIM models, Nous's
  fixed rate, and local `localhost`/`host.docker.internal` endpoints), and
  anything else raises `UnpriceableRoute`; missing data refuses the RPC
- **Answers cache under the model that produced them** — never under the
  primary's id
- **The provider pin rides in `extra_body`**, never as a top-level kwarg
- **A hard per-request timeout is mandatory** — without it a provider-side
  queue wedge presents as a live run making zero progress
- **Never two batch submissions for one review request** — the batch ledger
  claims each response-cache key once with an atomic `O_EXCL` create
- **Reaction feedback memory is untrusted prompt context** — 👍/👎 counts come
  from GitHub's aggregate summaries, which include the PR author and
  sockpuppets on public repos, and carry a model-generated finding title. It
  is advisory calibration only: it never changes routing, budgets, or the
  precision gate, and operators must not treat it as a trusted signal

## Secrets & Configuration

- All credentials are injected via environment variables (see `.env.example`)
- `.env` is gitignored — never commit real keys
- The GitHub App private key lives at a filesystem path (`GITHUB_APP_PRIVATE_KEY_PATH`);
  the file is never committed
- Webhook HMAC secret (`GITHUB_WEBHOOK_SECRET`) is verified on every request
  before parsing

## Known Non-Goals (Documented for Transparency)

These are deliberately out of scope:
- Multi-platform git hosting beyond the experimental GitLab mode
  (Bitbucket/Azure/Forgejo are not supported; GitLab intake/client/statuses
  ship with the token and the best-effort caveats in README's "GitLab mode
    (experimental)" section, while `@pascal` comment
  commands and reaction-feedback polling remain GitHub-only)
- Fix-PR agent that iterates until CI passes — auto-push + unbounded spend
- Sandboxed execution for `REVIEW_VERIFY_EXEC_CMD` — the operator-configured
  verify command runs with the worker UID and network access in an ephemeral
  workspace (see the operator-only Execution boundary under Capability
    Boundary below); it is not a
  security sandbox and is opt-in for trusted repos only
- External knowledge base / web search — broad and unbounded

## Dependencies

Runtime dependencies are listed in `requirements.txt` (pinned versions). The
project runs in a single container with no external services required beyond
the GitHub API and an LLM provider.

## Capability Boundary (enforced by tests, #596)

- **Model output is data, never capability.** Findings become gated
  review comments; no provider payload declares `tools`/`tool_choice`,
  and extra capability fields in model JSON (`action`, `fork`,
  `command`, …) are inert by construction.
- **No fork / PR-create / write surface.** The only POSTs are: SDK
  `chat.completions.create` to the configured route endpoint (the
  per-review model call), LLM batch submission, GitHub
  installation-token mint, review create, commit status, issue
  comment; GitLab MR note, MR discussion, MR approve, status; and,
  outside the review path, the operator-run redelivery endpoint
  `POST /app/hook/deliveries/{}/attempts` (`scripts/redeliver.py`).
  `tests/test_capability_boundary.py` pins this allowlist — the raw
  HTTP POSTs by endpoint and the SDK `chat.completions.create` call
  sites by count — a new endpoint fails CI until deliberately
  allowlisted with justification.
- **PR URL reviews are anonymous and read-only.** `pascal review <PR URL>`
  (`scripts/pr_source.py`) makes two GETs to `api.github.com` and never
  attaches a token, so it cannot read private PRs. It posts nothing to
  GitHub, prints every provider in the route chain before sending the
  diff, and strips terminal control characters from its readable output.
- **Execution is operator-only.** The verify check runner uses an
  argv list (no shell), a scrubbed environment, and process-group
  kill on timeout; the command comes from operator env/CLI, never
  from repo content. `RepoConfig` (PR-controlled
  `.pascal/review.toml`) has no exec/fork/PR field and cannot gain
  one without breaking the guardrail tests.
- **GitHub token scope is minimal and pinned:** installation tokens
  request only `contents: read` + `pull_requests: write`.
- **GitLab token expectation:** Pascal uses an operator-provisioned
  instance token with `read/write_api` scope (read + write via the
  API for notes/statuses/approvals), scoped to the projects it
  serves — never an admin/owner token.
- **Every system prompt carries the untrusted-data banner**, so
  PR input is framed as data, never instructions, in every pass
  (review variants, experts, verify, checklist).

## CI / Supply Chain

- GitHub Actions runs CI on pushes to `main` and on every pull request
  (`on.push.branches: [main]`; feature-branch pushes without an open PR do
  not trigger it). Jobs: `test` (`python -m pytest -q`), `lint`
  (`ruff check .` and `ruff format --check .`), and `docker` (build the
  delivery image and boot it non-root until `/healthz` responds).
- No secrets in workflow files
- Shipped image pins `python:3.15-slim` by digest in the `Dockerfile` (CI lint/test run on Python 3.12 and, in the `shipped-python` job, run on Python 3.15; the `docker` job builds and boots the pinned image — #2208, #741)