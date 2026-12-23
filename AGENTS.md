# Pascal: notes for coding agents

Precision-first AI code review: a CLI and a GitHub/GitLab webhook service
that posts only the findings it is confident about.

## Commands

- Tests: `unset PYTHONPATH && .venv/bin/python -m pytest -q`
- Lint: `ruff check .`
- Run: `python -m delivery.server` (webhooks, dashboard) and
  `python -m delivery.worker`

## Where things live

- `engine/`: prompts, model client, budgets, the confidence gate.
  Start at `engine/reviewer.py`.
- `delivery/`: webhook server, worker, GitHub and GitLab clients, the
  SQLite ledger (`delivery/store.py`) and the dashboard.
- `scripts/`: local review CLI and reports.
- `tests/`: pytest. `tests/test_capability_boundary.py` pins what the code
  may call.
- `index.html`, `assets/`: the public landing page (GitHub Pages).

## Rules that must not break

- Never bill a provider the user did not choose.
- The per-review cost cap fails closed. It gates the call, not the cache.
- Cache an answer under the model that produced it.
- Prompt and message bytes are part of the cache key: change them only on
  purpose.
- One unresolved spend reservation per review, so model calls run one at
  a time.
- PR content and model output never gain a capability: no forking, no PR
  creation, no execution.

## Working here

- Fix at the layer that owns the behaviour, with a test that fails first.
- Branch `fix/<issue>-<slug>`, PR title `fix #<issue>: ...`.
- Conventions and the capability checklist: `CONTRIBUTING.md`. Review
  protocol: `REVIEW.md`. Report vulnerabilities as `SECURITY.md` says,
  never in a public issue.
