# Contributing to Pascal

Thank you for considering contributing to Pascal! This document outlines the
process and standards for contributions.

## Quick Start

See the [README](README.md#quick-start) for local setup and running the
webhook server + worker.

## Development Workflow

1. **Fork → branch → PR** — small, focused changes preferred
2. **All changes pass `/review` loop** — an independent reviewer must return
   zero findings before merge (see [REVIEW.md](REVIEW.md))
3. **Tests green**: `unset PYTHONPATH && .venv/bin/python -m pytest -q`
4. **No secrets committed** — `.env` is gitignored; never commit real keys

## Code Style

- Python 3.12+
- Type hints on all public functions (checked by tests)
- Ruff (`ruff check engine delivery scripts tests`, config in `ruff.toml`)
  runs in CI — keep it clean; there is no auto-formatter in CI, so format
  added regions yourself (ruff/black locally)
- Prefer consolidation over duplication; reuse existing abstractions
- Match the existing style of the file you're editing

## Review Protocol

Every change goes through the independent review loop defined in
[REVIEW.md](REVIEW.md). The loop ends when a round returns zero genuine
findings. The key invariants (from REVIEW.md) are:

- **Never bill an unchosen provider** — a route without its key is skipped
- **The cost cap gates the RPC, not the cache** — fail-closed per-review budget
- **Delivery's per-review cap is fail-closed and separate** from the legacy
  blended-rate guard
- **Answers cache under the model that produced them**
- **A hard per-request timeout is mandatory**

## Testing

Run the full suite:
```bash
unset PYTHONPATH && .venv/bin/python -m pytest -q
```

Key test modules:
- `tests/test_delivery_*.py` — webhook, worker, GitHub API, payload, store
- `tests/test_reviewer.py` — parse robustness, gate integration
- `tests/test_prompt.py` — structure, truncation, version stamping
- `tests/test_*.py` — budget, client, providers, schema, gate, verify

## Reporting Security Issues

See [SECURITY.md](SECURITY.md) for how to report potential vulnerabilities.

## License

By contributing, you agree that your contributions will be licensed under the
MIT License (see [LICENSE](LICENSE)).