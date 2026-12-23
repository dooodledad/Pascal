"""Deploy-path boot contract: what delivery/entrypoint.sh wires together.

These tests pin the two processes the entrypoint starts — the webhook server
must answer /healthz and the worker must exit cleanly on an empty queue —
so a Docker deploy can trust the shell wrapper without a Docker host.
"""

import http.client
import threading
from pathlib import Path
from typing import cast

from delivery.github import GitHubApp
from delivery.server import create_server
from delivery.store import DeliveryStore
from delivery.worker import DeliveryWorker
from engine.config import Settings

SECRET = "webhook-secret-for-tests"
# #837: anchor repo-file reads at the repository root so the file
# passes from any invocation cwd (IDE runners, parent-dir pytest),
# not just from the repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent


def _serve(store):
    server = create_server(store=store, secret=SECRET, port=0)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    return server, thread


def test_create_server_rejects_whitespace_only_secret(tmp_path):
    """Regression #985: whitespace-only secret is a guessable HMAC key."""
    import pytest
    from delivery.server import create_server as _cs

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    with pytest.raises(ValueError):
        _cs(store=store, secret="   ", port=0)


def test_create_server_padded_secret_matches_stripped_hmac(tmp_path):
    """Regression #976: padded secret normalized so stripped signer matches."""
    import hashlib
    import hmac as _hmac
    import http.client as _hc
    import json as _json

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server = create_server(store=store, secret="  webhook-secret-for-tests  ", port=0)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    try:
        body = _json.dumps(
            {
                "action": "opened",
                "installation": {"id": 3},
                "repository": {"full_name": "owner/repo"},
                "pull_request": {
                    "number": 17,
                    "draft": False,
                    "head": {"sha": "a" * 40},
                },
            }
        ).encode()
        sig = "sha256=" + _hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()
        conn = _hc.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request(
            "POST",
            "/github/webhook",
            body=body,
            headers={
                "X-GitHub-Event": "pull_request",
                "X-GitHub-Delivery": "d976",
                "X-Hub-Signature-256": sig,
            },
        )
        resp = conn.getresponse()
        assert resp.status in (200, 202)
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_dockerfile_runs_nonroot_with_deps_split():
    """Regression #58: selective COPY, non-root USER, no pytest in image."""
    dockerfile = (REPO_ROOT / "Dockerfile").read_text()
    assert not any(
        line.strip().startswith("COPY . .") for line in dockerfile.splitlines()
    )
    # #988: code tree must be root-owned (no --chown to pascal) so the
    # runtime UID cannot overwrite entrypoint/engine; data/ stays owned.
    for needed in (
        "COPY engine/ engine/",
        "COPY delivery/ delivery/",
        "COPY scripts/ scripts/",
    ):
        assert needed in dockerfile
    # #1558: the marker must be present (a reworded comment must fail,
    # not flip the guard to unconditional True), then check the whole
    # pre-data segment unconditionally.
    assert "# Copy only" in dockerfile
    pre_data = dockerfile.split("RUN mkdir -p data")[0]
    assert "--chown=pascal" not in pre_data.split("# Copy only", 1)[1]
    assert "chown pascal:pascal data" in dockerfile
    lines = [line.strip() for line in dockerfile.splitlines()]
    assert "USER pascal" in lines
    assert lines.index("USER pascal") < lines.index(
        'ENTRYPOINT ["sh", "/app/delivery/entrypoint.sh"]'
    )
    assert "pytest" not in (REPO_ROOT / "requirements.txt").read_text()
    assert "pytest" in (REPO_ROOT / "requirements-dev.txt").read_text()
    # httpx2 has no direct runtime pin: it is a test fake provider
    # (test_budgeted_client). It still reaches the runtime image
    # transitively via openai 3.x's SDK-3 transport (#1656).
    runtime_reqs = (REPO_ROOT / "requirements.txt").read_text()
    assert "httpx2" not in runtime_reqs
    assert "httpx2" in (REPO_ROOT / "requirements-dev.txt").read_text()
    # #1656: every direct runtime requirement must carry a next-major
    # upper bound so a breaking major cannot enter the image silently.
    req_lines = [
        line.strip()
        for line in runtime_reqs.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert req_lines

    def _specifier_parts(line: str) -> list[str]:
        # Strip any inline comment and environment marker, then split the
        # requirement specifier on commas: a marker like
        # `; python_version<"3.12"` or a trailing `# ...<...` comment must
        # not satisfy (or defeat) the upper-bound check.
        spec = line.split("#", 1)[0].split(";", 1)[0].strip()
        if " @ " in spec:
            return []
        name = spec
        for sep in ("==", ">=", "<=", "!=", "~=", ">", "<"):
            name = name.split(sep, 1)[0]
        rest = spec[len(name) :]
        return [name.strip()] + [
            part.strip() for part in rest.split(",") if part.strip()
        ]

    for line in req_lines:
        parts = _specifier_parts(line)
        assert parts, f"unparseable runtime requirement: {line}"
        # An exact pin (#203) bounds the major as tightly as `<N` does.
        assert any(
            part.startswith("==")
            or (part.startswith("<") and not part.startswith("<="))
            for part in parts[1:]
        ), f"runtime dependency lacks an upper bound: {line}"
    openai_specs = [
        _specifier_parts(line) for line in req_lines if line.startswith("openai")
    ]
    assert len(openai_specs) == 1
    assert openai_specs[0][0] == "openai"
    # openai stays on major 3, the SDK generation the image is built for.
    assert any(part.startswith("==3.") for part in openai_specs[0][1:])


def test_dockerfile_app_root_dir_is_pascal_writable_419():
    """Regression #419: dashboard backup-model save writes a temp file in
    the parent of .env (/app), so /app itself must be pascal-owned while
    the code trees stay root-owned."""
    dockerfile = (REPO_ROOT / "Dockerfile").read_text()
    assert "chown pascal:pascal /app" in dockerfile
    # still no recursive chown of the code trees (#988)
    assert (
        "--chown=pascal"
        not in dockerfile.split("RUN mkdir -p data")[0].split("# Copy only", 1)[1]
    )
    assert dockerfile.index("chown pascal:pascal /app") < dockerfile.index(
        "USER pascal"
    )


def test_dockerfile_pin_comment_and_ci_cover_shipped_python_version():
    """Regression #741: the Dockerfile pin comment still named 3.12-slim
    after dependabot bumped FROM to a newer tag, and CI only exercised 3.12
    while the image shipped another interpreter. The comment must name the
    FROM tag's version and CI must have a job running lint + tests on it."""
    import re

    dockerfile = (REPO_ROOT / "Dockerfile").read_text()
    m = re.search(r"^FROM python:([0-9.]+)-slim@sha256:", dockerfile, re.M)
    assert m, "Dockerfile FROM python:<version>-slim@sha256: not found"
    shipped = m.group(1)
    assert f"verified Python {shipped}." in dockerfile
    ci = (REPO_ROOT / ".github/workflows/ci.yml").read_text()
    jobs = re.split(r"\n  (?=[a-z][a-z0-9-]*:\n)", ci)
    wanted = (
        f'python-version: "{shipped}"',
        "python -m pytest -q",
        "ruff check .",
    )
    assert any(all(text in job for text in wanted) for job in jobs), (
        f"no CI job runs lint + tests on shipped Python {shipped}"
    )


def test_runtime_requirements_are_exact_pinned_203():
    """Regression #203: runtime deps were range-pinned (>=/,<), so a
    Docker rebuild could resolve a brand-new upstream release with no
    repo change while SECURITY.md claims pinned versions."""
    raw = (REPO_ROOT / "requirements.txt").read_text()
    lines = [
        line.split("#", 1)[0].strip()
        for line in raw.splitlines()
        if line.split("#", 1)[0].strip()
    ]
    assert lines
    for line in lines:
        assert line.count("==") == 1, f"runtime dep not exact-pinned: {line!r}"
        name, version = line.split("==", 1)
        assert name and name.strip() == name
        assert version and not any(
            operator in name + version
            for operator in ("<", ">", "~", "!", "*", ",", " ")
        ), f"runtime dep not exact-pinned: {line!r}"


def test_dev_requirements_are_exact_pinned():
    """Regression #766: requirements-dev.txt floated pytest (>=) and httpx2
    (>=,<3) while ruff was exact-pinned, so every CI run resolved fresh and
    could break main with no repo change. Pytest, ruff and httpx2 must be
    exact-pinned with `==`; dependabot-pip proposes bumps."""
    import re

    lines = [
        line.strip()
        for line in (REPO_ROOT / "requirements-dev.txt").read_text().splitlines()
        if line.strip() and not line.strip().startswith(("#", "-"))
    ]
    pins: dict[str, str] = {}
    for line in lines:
        m = re.match(r"^([A-Za-z0-9_.-]+)(.*)$", line)
        assert m, f"unparsable requirements line: {line!r}"
        name = m.group(1).lower()
        assert name not in pins, f"{name} is listed twice"
        pins[name] = m.group(2).strip()
    for name in ("pytest", "ruff", "httpx2"):
        assert name in pins, name
        assert re.fullmatch(r"==[0-9][A-Za-z0-9.+-]*", pins[name]), (
            name,
            pins[name],
        )


def _dockerignore_ignored(path: str, patterns: list[str]) -> bool:
    """Minimal matcher for the pattern shapes .dockerignore uses:
    patterns without a slash anchor at the context root; `**/`
    matches at any depth; `*` matches within one path segment;
    a trailing `/` matches that directory and everything under it."""
    import fnmatch

    def matches(pat: str, target: str) -> bool:
        if pat.endswith("/"):
            pat = pat[:-1]
            if "**" in pat:
                return any(fnmatch.fnmatch(seg, pat[3:]) for seg in target.split("/"))
            return fnmatch.fnmatch(target.split("/")[0], pat)
        if "**" in pat:
            head, _, tail = pat.partition("**/")
            segments = target.split("/")
            if head:
                if not target.startswith(head):
                    return False
                segments = target[len(head) :].split("/")
            return any(fnmatch.fnmatch(seg, tail) for seg in segments)
        return len(target.split("/")) == len(pat.split("/")) and all(
            fnmatch.fnmatch(t, p) for t, p in zip(target.split("/"), pat.split("/"))
        )

    return any(
        matches(p.strip(), path)
        for p in patterns
        if p.strip() and not p.strip().startswith("#")
    )


def test_dockerignore_excludes_nested_secrets_and_sqlite_sidecars():
    """Regression #1008: patterns without a slash anchor at the
    context root, so `.env`/`*.sqlite3` never matched nested copies
    inside the explicitly COPYed trees (engine/, delivery/, scripts/)
    — a dropped private key or .env under engine/ would ship in the
    image. The any-depth `**/` forms must cover them, including
    sqlite -wal/-shm sidecars."""
    patterns = (REPO_ROOT / ".dockerignore").read_text().splitlines()
    ignored = [
        ".env",
        "engine/.env",
        "delivery/.env",
        "scripts/.env",
        "engine/private.pem",
        "delivery/app.key",
        "scripts/id_rsa",
        "engine/credentials.json",
        "delivery/delivery.sqlite3",
        "engine/app.sqlite3-wal",
        "engine/app.sqlite3-shm",
        "data/x.sqlite3",
        "engine/nested/deep/.env",
    ]
    for path in ignored:
        assert _dockerignore_ignored(path, patterns), path
    # Source files that ship must stay in-context.
    for path in (
        "engine/config.py",
        "delivery/server.py",
        "scripts/review.py",
        "index.html",
        "delivery/dashboard.html",
    ):
        assert not _dockerignore_ignored(path, patterns), path


def test_dockerignore_excludes_nested_pycache_and_egg_info():
    """Regression #763: bare `__pycache__/` and `*.egg-info/` only match at
    the build-context root, so nested bytecode/build artifacts inside the
    explicitly COPYed trees (engine/, delivery/, scripts/) still entered the
    image. The any-depth forms must exclude them while leaving source
    files in-context."""
    patterns = (REPO_ROOT / ".dockerignore").read_text().splitlines()
    ignored = [
        "__pycache__",
        "__pycache__/x.pyc",
        "engine/__pycache__",
        "engine/__pycache__/reviewer.cpython-312.pyc",
        "delivery/nested/__pycache__/store.cpython-312.pyc",
        "scripts/__pycache__/review.cpython-312.pyc",
        "engine/pascal.egg-info",
        "delivery/pascal.egg-info/PKG-INFO",
        "engine/nested/pkg.egg-info/SOURCES.txt",
    ]
    for path in ignored:
        assert _dockerignore_ignored(path, patterns), path
    for path in ("engine/config.py", "delivery/server.py", "scripts/review.py"):
        assert not _dockerignore_ignored(path, patterns), path


def test_docker_deploy_supports_0600_host_private_key_416():
    """Regression #416: the documented docker run bind-mounts a chmod 600
    host key, which the image's default uid 10001 cannot read. The README
    recipe must run as the host uid (--user) with a host-owned data dir,
    and the CI smoke must use a 0600 runner-owned key so the mismatch is
    caught."""
    readme = (REPO_ROOT / "README.md").read_text()
    docker_block = readme.split("### 6. Deploy with Docker", 1)[1].split(
        "## GitHub App Setup", 1
    )[0]
    assert '--user "$(id -u):$(id -g)"' in docker_block
    assert 'mkdir -p "$HOME/.config/pascal/data"' in docker_block
    assert '-v "$HOME/.config/pascal/data:/app/data"' in docker_block
    assert (
        '-v "$HOME/.config/pascal/private-key.pem:/app/private-key.pem:ro"'
        in docker_block
    )
    assert "chmod 600" in docker_block
    assert "chmod 644" in docker_block  # explicitly warned against
    assert "pascal-data:/app/data" not in docker_block
    ci = (REPO_ROOT / ".github/workflows/ci.yml").read_text()
    docker_job = ci.split("  docker:", 1)[1].split("  test:", 1)[0]
    assert 'chmod 600 "$RUNNER_TEMP/gh-key.pem"' in docker_job
    assert '--user "$(id -u):$(id -g)"' in docker_job
    assert '-v "$RUNNER_TEMP/pascal-data:/app/data"' in docker_job
    assert 'mkdir -p "$RUNNER_TEMP/pascal-data"' in docker_job
    # The default user is read from the image that this job builds.
    assert "docker build -t pascal-delivery:test ." in docker_job
    assert "'{{.Config.User}}' pascal-delivery:test)" in docker_job


def test_both_loopback_curls_bypass_proxy():
    """Regression #701 (+ #531 follow-up): both loopback curl probes —
    the Dockerfile HEALTHCHECK and the entrypoint's readiness wait —
    must bypass any http_proxy from the environment, or a proxied
    deployment routes the health probe to the proxy and fails
    against a healthy server."""
    dockerfile = (REPO_ROOT / "Dockerfile").read_text()
    assert 'curl -fsS --noproxy "*" "http://$probe:$port/healthz"' in dockerfile
    assert "effective_webhook_port" in dockerfile
    entrypoint = (REPO_ROOT / "delivery/entrypoint.sh").read_text()
    assert (
        'curl -fsS --noproxy "*" --connect-timeout 2 --max-time 3 '
        '"http://${_PROBE_HOST}:${GITHUB_WEBHOOK_PORT:-8765}/healthz"' in entrypoint
    )


def test_healthz_ok(tmp_path):
    """The health endpoint the entrypoint waits on returns 200."""
    store = DeliveryStore(str(tmp_path / "delivery.sqlite3"))
    server, _ = _serve(store)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        conn.request("GET", "/healthz")
        resp = conn.getresponse()
        assert resp.status == 200
        conn.close()
    finally:
        server.server_close()


def test_worker_once_empty_queue_exits_cleanly(tmp_path, monkeypatch):
    """The worker (--once) with no queued jobs returns without error.

    This is the entrypoint's foreground process: on an empty ledger it must
    loop once, find nothing, and exit 0 — a fresh deploy should not spin or
    crash before the first webhook lands.
    """
    store = DeliveryStore(str(tmp_path / "delivery.sqlite3"))
    # empty queue: github/settings are never touched, so cast stands in for the
    # real GitHubApp/Settings the entrypoint would construct from env
    worker = DeliveryWorker(
        store,
        github=cast(GitHubApp, None),
        settings=cast(Settings, None),
        budget_usd="1.0",
        max_completion_tokens=1000,
        dry_run=True,
    )
    result = worker.run_once(worker_id="boot-check")
    assert result is None


def test_gitignore_and_dockerignore_cover_keys_and_artifacts_325(tmp_path):
    """Regression #325: SECURITY.md promises private keys are never
    committed and draft_rules outputs go to ./draft-rules/, but
    .gitignore did not cover *.pem, .env.*, draft-rules/, or sqlite
    databases/WAL sidecars; .dockerignore lacked an explicit root-level
    *.pem/.env.* pattern. .gitignore also had a duplicated /.tmp/ line
    and a dead !.hermes/plans/ negation overridden by /.hermes/plans/."""
    import shutil
    import subprocess

    lines = (REPO_ROOT / ".gitignore").read_text().splitlines()
    assert lines.count("/.tmp/") == 1
    assert "!.hermes/plans/" not in lines
    assert "/.hermes/plans/" not in lines

    repo = tmp_path / "ignorecheck"
    repo.mkdir()
    shutil.copy(REPO_ROOT / ".gitignore", repo / ".gitignore")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    for ignored in (
        "private-key.pem",
        ".env.local",
        "draft-rules/x.md",
        "delivery.sqlite3",
        "data.sqlite3-wal",
        "data.sqlite3-shm",
    ):
        result = subprocess.run(["git", "check-ignore", "-q", ignored], cwd=repo)
        assert result.returncode == 0, ignored
    # The documented template must stay committable.
    template = subprocess.run(["git", "check-ignore", "-q", ".env.example"], cwd=repo)
    assert template.returncode != 0

    docker_lines = (REPO_ROOT / ".dockerignore").read_text().splitlines()
    assert "*.pem" in docker_lines
    assert ".env.*" in docker_lines
