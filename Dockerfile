# Pascal delivery image: webhook server + worker in one container.
# Pinned by digest: what 3.12-slim resolves to at pin time (#385);
# bump deliberately by updating the digest (and tag) together.
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

WORKDIR /app

# deps first for layer caching; runtime deps only (pytest/ruff are dev-only)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# curl backs the HEALTHCHECK and the entrypoint's readiness wait
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Non-root runtime user: server+worker parse untrusted webhook payloads
# and PR diffs, so they must not run as root (#58).
RUN groupadd --system pascal \
    && useradd --system --gid pascal --uid 10001 --home-dir /app pascal

# Copy only the runtime tree (never COPY . . — untracked local artifacts
# must not ship in the image); owned by the runtime user.
COPY --chown=pascal:pascal engine/ engine/
COPY --chown=pascal:pascal delivery/ delivery/
COPY --chown=pascal:pascal scripts/ scripts/

# data dir for the SQLite ledger (REVIEW_DELIVERY_DB) and response cache
RUN mkdir -p data && chown pascal:pascal data

USER pascal

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD curl -fsS --noproxy "127.0.0.1" http://127.0.0.1:${GITHUB_WEBHOOK_PORT:-8765}/healthz || exit 1

STOPSIGNAL SIGTERM

ENTRYPOINT ["sh", "delivery/entrypoint.sh"]
