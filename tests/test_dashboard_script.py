"""Run the dashboard's own <script> in node against a stub DOM.

Pins behaviour, not markup: what is fetched and in what order, what the
user sees as text, and that untrusted strings never reach an HTML sink.
"""

import json
import os
import re
import shutil
import subprocess

import pytest

from delivery.server import DASHBOARD_HTML

NODE = shutil.which("node")
# CI installs node, so there a missing node fails these tests instead of
# hiding them. Elsewhere they are skipped (#1167).
pytestmark = pytest.mark.skipif(
    NODE is None and not os.environ.get("CI"), reason="node is not installed"
)

HARNESS = r"""
const {ids, script, scenario} = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const created = [];
function node(tag) {
  const listeners = {};
  return {
    tagName: tag, children: [], className: '', attributes: {}, _text: '', _value: undefined,
    get textContent() { return this._text + this.children.map(c => c.textContent).join(''); },
    set textContent(v) { this._text = String(v); this.children = []; },
    set innerHTML(v) { throw new Error('innerHTML used'); },
    set outerHTML(v) { throw new Error('outerHTML used'); },
    insertAdjacentHTML() { throw new Error('insertAdjacentHTML used'); },
    get value() {
      if (this._value !== undefined) return this._value;
      return this.tagName === 'select' && this.children.length ? this.children[0].value : '';
    },
    set value(v) { this._value = v; },
    appendChild(child) { this.children.push(child); return child; },
    append(...items) {
      items.forEach(i => this.appendChild(typeof i === 'string' ? textNode(i) : i));
    },
    replaceChildren(...items) { this._text = ''; this.children = []; this.append(...items); },
    setAttribute(k, v) { this.attributes[k] = String(v); },
    getAttribute(k) { return k in this.attributes ? this.attributes[k] : null; },
    addEventListener(type, fn) { (listeners[type] = listeners[type] || []).push(fn); },
    dispatch(type) { (listeners[type] || []).forEach(fn => fn({preventDefault() {}})); },
  };
}
function textNode(text) { const n = node('#text'); n.textContent = text; return n; }
const byId = {};
ids.forEach(([id, tag]) => { byId[id] = node(tag); });
global.document = {
  getElementById: id => byId[id] || null,
  createElement: tag => { created.push(tag); return node(tag); },
  createElementNS: (_ns, tag) => { created.push(tag); return node(tag); },
  createTextNode: textNode,
  write() { throw new Error('document.write used'); },
};
const storage = Object.assign({}, scenario.storage || {});
const blocked = () => { throw new Error('SecurityError: storage is blocked'); };
global.sessionStorage = scenario.storageBlocked ? {getItem: blocked, setItem: blocked} : {
  getItem: k => (k in storage ? storage[k] : null),
  setItem: (k, v) => { storage[k] = String(v); },
};
const calls = [];
const held = {};
const queues = scenario.responses;
global.fetch = (path, options = {}) => {
  calls.push({path, method: options.method || 'GET', headers: options.headers || {},
              body: options.body || null});
  const spec = (queues[path] || []).shift();
  if (!spec) return Promise.reject(new TypeError('unexpected request ' + path));
  const response = () => ({
    ok: spec.status < 400, status: spec.status,
    json: () => new Promise((ok, bad) => {
      try { ok(spec.text !== undefined ? JSON.parse(spec.text) : spec.body); } catch (e) { bad(e); }
    }),
    text: () => Promise.resolve(spec.text !== undefined ? spec.text : JSON.stringify(spec.body)),
  });
  if (!spec.hold) return Promise.resolve(response());
  return new Promise(resolve => { held[spec.hold] = () => resolve(response()); });
};
// The page refreshes itself on a timer (#1322), which would keep node alive.
global.setInterval = () => 0;
const settle = () => new Promise(resolve => setTimeout(resolve, 5));
(async () => {
  eval(script);
  await settle();
  for (const [action, id, value] of scenario.actions || []) {
    if (action === 'click' || action === 'change') byId[id].dispatch(action);
    else if (action === 'set') byId[id].value = value;
    else if (action === 'release') held[id]();
    await settle();
  }
  const byTag = (el, out) => {
    for (const c of el.children) {
      (out[c.tagName] = out[c.tagName] || []).push(c.textContent);
      byTag(c, out);
    }
    return out;
  };
  const dom = {};
  for (const [id, el] of Object.entries(byId)) {
    dom[id] = {text: el.textContent, value: el.value, disabled: !!el.disabled,
               children: el.children.map(c => c.textContent), tags: byTag(el, {})};
  }
  console.log(JSON.stringify({dom, calls, storage, created}));
})().catch(e => { console.error(e.stack); process.exit(1); });
"""


def _run(responses, *, storage=None, actions=(), storage_blocked=False):
    tags = re.findall(r"<([a-z0-9]+)\b[^>]*?\bid=\"([^\"]+)\"", DASHBOARD_HTML)
    ids = [(element_id, tag) for tag, element_id in tags]
    script = re.search(r"<script>(.*)</script>", DASHBOARD_HTML, re.S).group(1)
    scenario = {
        "responses": responses,
        "storage": storage or {},
        "actions": list(actions),
        "storageBlocked": storage_blocked,
    }
    assert NODE, "node is not installed"
    done = subprocess.run(
        [NODE, "-e", HARNESS],
        capture_output=True,
        text=True,
        timeout=30,
        input=json.dumps({"ids": ids, "script": script, "scenario": scenario}),
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _status(jobs=None, models=("m1", "m2"), **extra):
    body = {
        "jobs": jobs or {"complete": 2, "failed": 1},
        "worker_alive": True,
        "worker_last_seen_at": 0.0,
        "worker_last_seen_age_s": 4,
        "routes": [
            {
                "provider": "openrouter",
                "base_url": "https://openrouter.ai/api/v1",
                "models": list(models),
                "allowed_providers": [],
            }
        ]
        if models
        else [],
        "pass_mode": "single",
        "prompt_version": "v16",
        "min_confidence": 0.7,
        "allow_nits": False,
        "recent": [],
    }
    body.update(extra)
    return {"status": 200, "body": body}


COMMENT = {
    "path": "src/a.py",
    "line": 2,
    "body": "**[major/x] Guard it**\n\nBecause reasons.",
}


def _job(**overrides):
    job = {
        "repo": "o/r",
        "number": 7,
        "state": "complete",
        "head_sha": "abcdef0123",
        "comments_count": 1,
        "comments": [COMMENT],
    }
    job.update(overrides)
    return job


def _history(*jobs, **overrides):
    return {"status": 200, "body": {"jobs": list(jobs) or [_job(**overrides)]}}


def _ok(**over):
    return {"/api/status": [_status()], "/api/history?limit=20": [_history(**over)]}


def test_stored_secret_is_restored_sent_and_status_loads_before_history():
    out = _run(_ok(), storage={"pascal-secret": "s3cret"})
    assert out["dom"]["secret"]["value"] == "s3cret"
    assert [c["path"] for c in out["calls"]] == ["/api/status", "/api/history?limit=20"]
    assert {c["headers"]["X-Pascal-Secret"] for c in out["calls"]} == {"s3cret"}


def test_without_a_stored_secret_nothing_is_fetched_until_load():
    assert _run({})["calls"] == []
    out = _run(_ok(), actions=[("set", "secret", "typed"), ("click", "reload")])
    assert out["calls"][0]["headers"]["X-Pascal-Secret"] == "typed"
    assert out["storage"]["pascal-secret"] == "typed"


def test_shows_counts_routes_model_choices_and_history():
    history = _history(
        _job(comments_count=12),
        _job(number=8, state="queued", comments_count=0, comments=[]),
    )
    dom = _run(
        {"/api/status": [_status()], "/api/history?limit=20": [history]},
        storage={"pascal-secret": "s"},
    )["dom"]
    for state, count in (("complete", "2"), ("failed", "1")):
        assert any(state in c and count in c for c in dom["counts"]["children"]), state
    for expected in ("openrouter", "https://openrouter.ai/api/v1", "m1", "m2"):
        assert expected in dom["routes"]["text"]
    assert dom["backup-model"]["children"][-2:] == ["m1", "m2"]
    for expected in (
        "o/r#7",
        "complete",
        "abcdef0",
        "12",
        "src/a.py:2",
        "Guard it",
        "Because reasons.",
        "o/r#8",
        "queued",
        "No comments.",
    ):
        assert expected in dom["history"]["text"]


def test_a_slow_first_load_never_overwrites_a_newer_one():
    slow = dict(_status({"queued": 9}), hold="slow")
    responses = {
        "/api/status": [slow, _status({"complete": 1})],
        "/api/history?limit=20": [_history()],
    }
    out = _run(
        responses,
        storage={"pascal-secret": "s"},
        actions=[("click", "reload"), ("release", "slow")],
    )
    assert "complete" in out["dom"]["counts"]["text"]
    assert "9" not in out["dom"]["counts"]["text"]


def test_saving_the_backup_model_posts_the_selected_model():
    responses = _ok()
    responses["/api/backup-model"] = [{"status": 200, "body": {"status": "saved"}}]
    out = _run(
        responses,
        storage={"pascal-secret": "s"},
        actions=[("set", "backup-model", "m2"), ("click", "save-backup")],
    )
    post = out["calls"][-1]
    assert (post["path"], post["method"]) == ("/api/backup-model", "POST")
    assert json.loads(post["body"]) == {"model": "m2"}
    assert post["headers"]["Content-Type"] == "application/json"
    assert post["headers"]["X-Pascal-Secret"] == "s"
    assert "m2" in out["dom"]["backup-result"]["text"]
    assert "restart" in out["dom"]["backup-result"]["text"].lower()


def test_a_rejected_load_shows_the_server_status():
    out = _run(
        {"/api/status": [{"status": 401, "body": {"status": "unauthorized"}}]},
        storage={"pascal-secret": "wrong"},
    )
    assert "unauthorized" in out["dom"]["error"]["text"]
    assert [c["path"] for c in out["calls"]] == ["/api/status"]


def test_untrusted_strings_are_shown_as_text():
    hostile = "<img src=x onerror=alert(1)>"
    out = _run(
        _ok(
            repo=hostile,
            comments=[{"path": "</pre><script>x</script>", "line": 1, "body": hostile}],
        ),
        storage={"pascal-secret": "s"},
    )
    history = out["dom"]["history"]["text"]
    assert hostile in history and "</pre><script>x</script>" in history
    assert not {"img", "script"} & set(out["created"])


def test_a_rejected_save_says_why():
    responses = _ok()
    responses["/api/backup-model"] = [
        {"status": 400, "body": {"status": "unknown_model"}}
    ]
    out = _run(
        responses,
        storage={"pascal-secret": "s"},
        actions=[("set", "backup-model", "m2"), ("click", "save-backup")],
    )
    assert "unknown_model" in out["dom"]["backup-result"]["text"]


def test_a_late_history_reply_never_overwrites_a_newer_one():
    old = dict(_history(number=1), hold="old")
    responses = {
        "/api/status": [_status(), _status()],
        "/api/history?limit=20": [old, _history(number=2)],
    }
    out = _run(
        responses,
        storage={"pascal-secret": "s"},
        actions=[("click", "reload"), ("release", "old")],
    )
    assert "o/r#2" in out["dom"]["history"]["text"]
    assert "o/r#1" not in out["dom"]["history"]["text"]


def test_a_late_failure_never_hides_a_newer_load():
    late = {"status": 401, "body": {"status": "unauthorized"}, "hold": "late"}
    responses = {
        "/api/status": [late, _status()],
        "/api/history?limit=20": [_history()],
    }
    out = _run(
        responses,
        storage={"pascal-secret": "s"},
        actions=[("click", "reload"), ("release", "late")],
    )
    assert out["dom"]["error"]["text"] == ""
    assert "o/r#7" in out["dom"]["history"]["text"]
