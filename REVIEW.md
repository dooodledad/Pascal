# REVIEW.md — code and plan review protocol

The standing protocol for reviewing work in this repo: what a review
round is, what it must check, how findings close, and when the loop
terminates. It exists so every round — human or dispatched reviewer —
applies the same bar and no round re-derives the conventions from git
history. Review rounds that follow a different convention must say so
and say why.

## The loop

A `/review` (or any request to "review" a change, commit, or plan) runs
independent reviewer rounds over the change set:

1. **Dispatch one independent reviewer** with fresh context — never the
   implementer, never shared conversation state. The reviewer sees only
   what the dispatch brief carries (below) plus the repo itself.
2. **Adjudicate**: reproduce every finding at the current HEAD before
   fixing it. A reviewer's finding is a hypothesis; verify the repro,
   confirm which change introduced the defect (git log/diff the file),
   and check whether the pattern is pre-existing rather than yours.
   Findings that do not reproduce are reported as such, not silently
   dropped.
3. **Fix at the layer that owns the invariant**, with a regression test
   that is RED before the fix and GREEN after, mutation-checked for the
   cheap ones (revert the fix under a scratch copy — the test must
   fail).
4. **Commit per entanglement**: one commit per independent finding (each
   revertable on its own); one commit for a set only when the fixes
   share a function or fixture and cannot be staged apart without a
   half-broken intermediate. Enumerate the findings and the executed
   repro in the body either way.
5. **Re-review**: the next round re-verifies the prior fixes still hold
   (by execution, not by reading) and hunts for defects the prior round
   structurally could not see. Expect the defect class to change shape
   each round, not disappear.

**Termination bar:** only genuine defects count — incorrect behavior,
gameable mechanics, doc-vs-code drift, missing guards in the
established classes below. Stylistic preferences and speculative
hardening are not findings. The loop ends on a round that returns zero
findings with an explicit clean-approve; a nit manufactured to have
something to report is a defect in the review, not the code. A verdict
of approve-with-followups means the follow-ups close before the work
counts as done.

## The dispatch brief

The reviewer knows nothing about the conversation. Every round carries:

- Repo path, branch, the commit(s) under review, and the lineage recipe
  (`git show <sha>` — page per file; read every changed file's diff in
  full before writing a finding; cite path:line from the diff).
- The project's environment incantation (below) so tests run in the
  right interpreter.
- One scratch dir for all probes and mutation copies, and the rule that
  probes are written as files there — never `python -c` / heredoc
  (approval-gated; they stall the round).
- Review-only constraints: no edits, no commits, no billing calls.
- Known-open dispositions (below) so accepted items are not re-litigated.
- A structured deliverable: findings array (severity, path:line, finding,
  reproduction, verified-by-execution flag), verdict
  (approve / approve-with-followups / changes-required), and the
  viability read.
- The convergence bar, so the loop can actually terminate.

## Invariants

The engine's trust boundaries — a change that breaks any of these is a
finding regardless of what else it improves:

- **Never bill an unchosen provider.** A route whose key env var is unset
  is skipped, never invented; `REVIEW_MODEL` outside the flattened model
  set is refused; a route's provider allowlist binds BOTH the group
  ranking and the per-RPC pin; `allow_fallbacks: false` is deliberate —
  a silent provider substitution is the incident-2 failure mode.
- **The cost cap gates the RPC, not the cache.** A known over-cap blended
  rate refuses the route (`OverBudgetError`) and the chain falls through;
  an unmeasurable price (unreachable catalog, no eligible endpoint)
  degrades to an unpinned call — cost control is best-effort only where
  it cannot measure. A cached answer bills nothing and is never
  discarded for today's price.
- **Delivery's per-review cap is fail-closed and separate from the legacy
  blended-rate guard.** A budgeted job requires complete price/capacity bounds
  and a token-limit parameter advertised across every eligible provider
  variant. OpenRouter routes must resolve to a pinned priced provider; direct
  non-OpenRouter routes go through the same fail-closed gate via
  `direct_cost_bounds`, which admits only exact verified provider/endpoint/
  model entries (OpenAI's verified price policy, free NVIDIA NIM models,
  Nous's fixed rate, and local `localhost`/`host.docker.internal` endpoints at
  $0) and raises `UnpriceableRoute` otherwise. Missing data refuses the RPC
  rather than taking the legacy unpriced fallback. Persist a write-ahead reservation before each
  physical send, disable SDK retries and redirects, and keep ambiguous
  reservations until cost is reconciled. Reuse a settled answer only
  when its request fingerprint and serving attestation still match.
- **Answers cache under the model that produced them** — a group or
  fallback answer is never filed under the primary's id, and only
  successful responses are cached.
- **The provider pin rides in `extra_body`**, never as a top-level kwarg
  — the OpenAI SDK rejects unknown top-level arguments before the request
  reaches OpenRouter.
- **`:free` semantics**: free models are never catalog-fetched on the
  single-model pin path; free *variants* price from their OWN endpoint
  list, never the base id's paid catalog (base-catalog pricing misranks
  a $0 model and can cap-refuse it).
- **Non-finite data never wins a comparison.** NaN/garbage pricing and
  metadata are rejected at parse, not filtered at compare — NaN compares
  false against everything and would silently win `min()`.
- **A hard per-request timeout is mandatory.** Without it a
  provider-side queue wedge presents as a live run making zero progress.
- **Never two batch submissions for one review request.** The batch
  ledger (engine/batch.py) claims each response-cache key once with an
  atomic O_EXCL create; an open claim is adopted and polled, never
  resubmitted; a claim whose submission's fate is unknown (crash
  window) blocks batch for that one key permanently — the money risk of
  a repeat outweighs one key's batch availability.
- **The ROUTES table mirrors `~/.hermes/config.yaml`.** A new provider
  or model is a reviewed decision: edit the table AND the config
  together, never one.

## Defect classes

The shapes that recur here; check every changed surface for each:

1. **Refusal-gap**: a trust boundary that degrades where it must refuse,
   or refuses where it must degrade (knowable vs unknowable price,
   keyed vs keyless route).
2. **Silent substitution**: an answer, cache entry, or report labeled
   with an id that is not the one that produced it.
3. **Comparison poisoning**: a NaN/None/garbage candidate surviving
   into a min/max or sort it should not enter.
4. **Cache drift**: a cache key missing a field that changes the
   request (model, prompt version, reasoning), or a cached failure.
5. **Metric integrity**: unevaluable must read as
   n/a, never as a plausible measured 0.0; a set-scoped ratio is gated
   on denominator completeness; exact-arithmetic comparisons at bar
   boundaries; every documented criterion needs a command.
6. **Doc-vs-code drift**: README, commit message, or plan prose
   asserting behavior the code does not have — each sentence may be
   individually true and the claim still false.
7. **Guard integrity**: a regression test that passes with its guard
   removed proves nothing — mutation-check it once, cheaply.
8. **Live-payload drift**: OpenRouter field shapes are hypotheses until
   one read-only GET confirms them (flat vs percentile objects,
   variant catalogs). Never trust a field name from memory or from a
   sibling repo; verify once against the live response.
9. **Sibling-repo echo**: when the same feature exists in a sibling repo,
   mine that PR's review comments for defect classes and check each against
   this implementation — they encode defects its reviewers already found.

## Verification gates

- Tests: `cd <repo> && unset PYTHONPATH && .venv/bin/python -m pytest -q`.
  The `unset PYTHONPATH` is mandatory — the agent runtime leaks its own
  site-packages into PYTHONPATH, which shadows the venv and fabricates
  import failures that masquerade as pre-existing breakage. The suite
  must be fully green at HEAD; there are no known ambient failures. Only
  NEW failures against the base commit block a change; prove
  "pre-existing" claims from a worktree at the base commit, never from
  memory of an earlier run.
- Lint is enforced in CI: `ruff` is pinned in `requirements-dev.txt` (config
  in `ruff.toml`) and CI runs `ruff check .` and `ruff format --check .` over
  the whole tree — keep both clean (`ruff check --fix .`, `ruff format .`).
  The legacy `black` formatter is not installed in this venv; do not
  manufacture findings from its absence.
- Live data: read-only catalog GETs (`GET /models/{id}/endpoints`) are
  free and encouraged where a finding depends on payload shape; chat
  RPCs bill and are never run in a review. Never print or log a key.
- A live probe is written to a scratch file and run, never chained into
  a larger command — and never inside the repo.

## Plan reviews

Plans live in `.hermes/plans/`. A plan review checks:

- Every "repo fact" the plan asserts is verified against the repo now,
  not when the plan was written — plans rot faster than code.
- Commands in the plan are executable as written, in the repo's
  incantation; a plan block the author never ran is a finding.
- Scope is minimal for the goal, invariants it touches are named, and
  the exit condition is a command, not a feeling.
- Contradictions between the plan's prose and the code's actual
  invariants (e.g. replace-vs-append semantics) — each sentence can be
  individually true and the protocol still wrong.

## Known-open dispositions

Items accepted as open (deliberate non-features, unreachable checks,
pre-existing failures with base-commit evidence) are recorded in each
dispatch brief with the why. A reviewer flags a WRONG disposition; it
does not re-report the item as a new finding — otherwise every round
re-litigates the same accepted edge and the noise buries real findings.

## The viability read

Every round ends with one paragraph on whether the change serves the
engine's goal — precision-first review at aggressive cost floors — and
the operational risks it carries: cost surprises, selection flapping
between cycles, reports mislabeling what actually ran, a guard that
lies. Technical correctness and service viability are separate
verdicts; a change can be correct and still not worth its operational
risk.

Draft pull requests are not queued by Pascal webhooks. Mark the PR ready for review to queue it, or comment `@pascal review` on the draft to explicitly queue a review of that draft head (#1747).
