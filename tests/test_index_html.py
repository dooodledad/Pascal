import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parent.parent / "index.html"


def _script() -> str:
    html = PAGE.read_text(encoding="utf-8")
    match = re.search(r"<script>(.*?)</script>", html, re.S)
    assert match is not None
    return match.group(1)


def _run_node(source: str) -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not available")
    proc = subprocess.run(
        [node, "-e", source], capture_output=True, text=True, timeout=10
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_quick_start_copy_fallback_selects_text_when_clipboard_api_fails():
    """Regression #613: without navigator.clipboard (insecure origin)
    or on denial, the handler only swapped the button text to
    "Press Ctrl+C" but selected nothing — so Ctrl+C copied nothing
    and the page's main conversion path dead-ended. The fallback
    must select the #cmd contents before showing the hint."""
    script = _script()
    probe = """
const listeners = {};
const code = { innerText: 'cmd-text' };
const button = { textContent: 'Copy', addEventListener: (ev, fn) => { listeners[ev] = fn; } };
global.document = {
  querySelector: () => button,
  getElementById: (id) => (id === 'cmd' ? code : null),
  createElement: (tag) => ({ tagName: tag, value: '', style: {}, select: function() { global.__selectedValue = this.value; }, focus: function() {} }),
  createRange: () => { throw new Error('Range unavailable'); },
  body: { appendChild: function() { global.__appended = true; }, removeChild: function() { global.__removed = true; } },
};
global.document.execCommand = () => false;
Object.defineProperty(globalThis, 'navigator', { value: {}, configurable: true });  // insecure context: no clipboard API
const __selection = { range: null, removeAllRanges: function() { this.range = null; }, addRange: function(r) { this.range = r; } };
global.window = { getSelection: () => __selection };
__SCRIPT__
listeners['click']({ currentTarget: button });
setTimeout(() => {
  console.log(JSON.stringify({ text: button.textContent, selectedValue: global.__selectedValue || null, appended: !!global.__appended, removed: !!global.__removed }));
}, 10);
"""
    out = _run_node(probe.replace("__SCRIPT__", script))
    data = json.loads(out)
    assert data["text"] == "Press Ctrl+C"  # execCommand refused: nothing copied yet, selection is live for Ctrl+C
    assert data["selectedValue"] == "cmd-text"
    assert data["appended"] is True
    assert data["removed"] is False  # kept mounted so Ctrl+C copies from it


def test_quick_start_copy_uses_clipboard_api_when_available():
    """The happy path still uses navigator.clipboard and shows Copied."""
    script = _script()
    probe = """
const listeners = {};
const code = { innerText: 'cmd-text' };
const button = { textContent: 'Copy', addEventListener: (ev, fn) => { listeners[ev] = fn; } };
global.document = {
  querySelector: () => button,
  getElementById: (id) => (id === 'cmd' ? code : null),
  createElement: (tag) => ({ tagName: tag, value: '', style: {}, select: function() {}, focus: function() {} }),
  createRange: () => ({ selectNodeContents: function(n) { this.node = n; } }),
  body: { appendChild: function() {}, removeChild: function() {} },
};
Object.defineProperty(globalThis, 'navigator', { value: { clipboard: { writeText: (t) => { global.__copied = t; return Promise.resolve(); } } }, configurable: true });
const __selection = { range: null, removeAllRanges: function() { this.range = null; }, addRange: function(r) { this.range = r; } };
global.window = { getSelection: () => __selection };
__SCRIPT__
listeners['click']({ currentTarget: button });
setTimeout(() => {
  console.log(JSON.stringify({ text: button.textContent, copied: global.__copied || null }));
}, 10);
"""
    out = _run_node(probe.replace("__SCRIPT__", script))
    data = json.loads(out)
    assert data["text"] == "Copied"
    assert data["copied"] == "cmd-text"


def test_quick_start_copy_range_selection_shows_ctrl_c_hint():
    """Primary fallback path: Range selection succeeds, so the hint
    must appear (and the textarea legacy path must not run)."""
    script = _script()
    probe = """
const listeners = {};
const code = { innerText: 'cmd-text' };
const button = { textContent: 'Copy', addEventListener: (ev, fn) => { listeners[ev] = fn; } };
global.document = {
  querySelector: () => button,
  getElementById: (id) => (id === 'cmd' ? code : null),
  createElement: (tag) => ({ tagName: tag, value: '', style: {}, select: function() { global.__selectedValue = this.value; }, focus: function() {} }),
  createRange: () => ({ selectNodeContents: function(n) { this.node = n; } }),
  body: { appendChild: function() { global.__appended = true; }, removeChild: function() {} },
};
Object.defineProperty(globalThis, 'navigator', { value: {}, configurable: true });
const __selection = { range: null, removeAllRanges: function() { this.range = null; }, addRange: function(r) { this.range = r; } };
global.window = { getSelection: () => __selection };
__SCRIPT__
listeners['click']({ currentTarget: button });
setTimeout(() => {
  console.log(JSON.stringify({ text: button.textContent, appended: !!global.__appended, rangeOnCode: (__selection.range || {}).node === code }));
}, 10);
"""
    out = _run_node(probe.replace("__SCRIPT__", script))
    data = json.loads(out)
    assert data["text"] == "Press Ctrl+C"
    assert data["rangeOnCode"] is True
    assert data["appended"] is False  # primary path; no textarea created
