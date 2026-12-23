# Pascal delivery image: webhook server + worker in one container.
# Pinned by digest: verified Python 3.15.3 via the digest's image config
# (the 3.15-slim tag now resolves elsewhere, and tags move) (#385, #2208).
# Bump deliberately by updating the digest (and tag) together. Keep
# SECURITY.md's CI / Supply Chain section in sync with this pin (#2208).
FROM python:3.15-slim@sha256:b70a7fb3e60ceaf202ec9643be7d05cfddd334840ec58c54cda64242d743e41d

WORKDIR /app

# deps first for layer caching; runtime deps only (pytest/ruff are dev-only)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# curl backs the HEALTHCHECK and the entrypoint's readiness wait
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*

# Non-root runtime user: server+worker parse untrusted webhook payloads
# and PR diffs, so they must not run as root (#58). The code tree stays
# root-owned (above); data/ is the runtime user's only writable tree.
RUN groupadd --system pascal \
    && useradd --system --gid pascal --uid 10001 --home-dir /app pascal

# Copy only the runtime tree (never COPY . . — untracked local artifacts
# must not ship in the image); root-owned, read-only for the runtime
# user (#988) so verify-exec'd PR code cannot overwrite the entrypoint
# or engine and persist across restart. Only data/ is pascal-owned.
COPY engine/ engine/
COPY delivery/ delivery/
COPY scripts/ scripts/

# data dir for the SQLite ledger (REVIEW_DELIVERY_DB) and response cache.
# /app itself must also be pascal-owned (not recursive: the code trees stay
# root-owned) so the dashboard backup-model picker can create its temp file
# beside .env (#419).
RUN mkdir -p data && chown pascal:pascal data && chown pascal:pascal /app

USER pascal

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD probe=127.0.0.1; case "${GITHUB_WEBHOOK_HOST:-0.0.0.0}" in ''|0.0.0.0|127.0.0.1|localhost) probe=127.0.0.1 ;; ::|::1) probe='[::1]' ;; *:*) probe='['"${GITHUB_WEBHOOK_HOST}"']' ;; *) probe="${GITHUB_WEBHOOK_HOST}" ;; esac; port="$(python -c 'from delivery.server import effective_webhook_port; print(effective_webhook_port())' 2>/dev/null)"; case "$port" in ''|*[!0-9]*) port="${GITHUB_WEBHOOK_PORT:-8765}" ;; esac; curl -fsS --noproxy "*" "http://$probe:$port/healthz" || exit 1

STOPSIGNAL SIGTERM

ENTRYPOINT ["sh", "/app/delivery/entrypoint.sh"]
