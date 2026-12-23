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


def test_copy_script_tolerates_missing_button() -> None:
    """#1001: missing [data-copy] must not throw at load."""
    script = _script()
    probe = """
global.document = { querySelector: () => null, getElementById: () => null };
let loadThrew = null;
try { __SCRIPT__ } catch (e) { loadThrew = String(e); }
console.log(JSON.stringify({ loadThrew }));
"""
    out = _run_node(probe.replace("__SCRIPT__", script))
    assert json.loads(out)["loadThrew"] is None


def test_copy_handler_tolerates_missing_cmd() -> None:
    """#1001: missing #cmd must not throw in the click handler."""
    script = _script()
    probe = """
const listeners = {};
const button = { textContent: 'Copy', addEventListener: (ev, fn) => { listeners[ev] = fn; } };
global.document = { querySelector: () => button, getElementById: () => null,
  createElement: (tag) => ({ tagName: tag, value: '', style: {}, select: function() {}, focus: function() {} }),
  createRange: () => ({ selectNodeContents: function(n) { this.node = n; } }),
  body: { appendChild: function() {}, removeChild: function() {} } };
Object.defineProperty(globalThis, 'navigator', { value: { clipboard: { writeText: (t) => Promise.resolve() } }, configurable: true });
global.window = { getSelection: () => ({ removeAllRanges: function() {}, addRange: function() {} }) };
__SCRIPT__
let clickThrew = null;
try { listeners['click']({ currentTarget: button }); } catch (e) { clickThrew = String(e); }
console.log(JSON.stringify({ clickThrew, text: button.textContent }));
"""
    out = _run_node(probe.replace("__SCRIPT__", script))
    data = json.loads(out)
    assert data["clickThrew"] is None
    assert data["text"] == "Copy"


def _run_copy_probe(
    *,
    clipboard: str = "missing",
    range_throws: bool = False,
    exec_command: bool = False,
    selection_throws: bool = False,
    append_throws: bool = False,
    second_click_succeeds: bool = False,
) -> dict:
    """Drive the page's copy handler in node with a stub DOM (#1549).

    One parameterized harness for every copy-probe regression so a
    handler change is tested consistently in one place. Returns the
    observed label, selection/textarea state and throw status.
    """
    script = _script()
    probe = """
const CFG = __CFG__;
const listeners = {};
const button = {
  textContent: 'Copy', focused: false,
  addEventListener: (ev, fn) => { listeners[ev] = fn; },
  focus() { this.focused = true; },
};
const code = { innerText: 'cmd-text' };
let clipboardOk = CFG.clipboard === 'ok';
const created = [];
const removed = [];
const body = {
  appendChild: function(el) {
    if (CFG.append_throws) throw new Error('appendChild blocked');
    el.parentNode = body; global.__mounted = el;
  },
  removeChild: function(el) {
    removed.push(el); el.parentNode = null; global.__mounted = null;
  },
};
global.document = {
  querySelector: () => button,
  getElementById: (id) => (id === 'cmd' ? code : (id === 'copy-ta' ? (global.__mounted || null) : null)),
  createElement: (tag) => {
    const el = {
      tagName: tag, value: '', style: {}, parentNode: null, attrs: {},
      select: function() { global.__selectedValue = this.value; },
      focus: function() {},
      setAttribute: function(k, v) { this.attrs[k] = String(v); },
      getAttribute: function(k) { return this.attrs[k]; },
    };
    created.push(el);
    return el;
  },
  createRange: () => {
    if (CFG.range_throws) throw new Error('Range unavailable');
    return { selectNodeContents: function(n) { this.node = n; } };
  },
  body,
};
global.document.execCommand = () => CFG.exec_command;
let navigatorValue = {};
if (CFG.clipboard === 'ok' || CFG.clipboard === 'deny') {
  navigatorValue = { clipboard: { writeText: (t) => {
    if (!clipboardOk) return Promise.reject(new Error('denied'));
    global.__copied = t; return Promise.resolve();
  } } };
} else if (CFG.clipboard === 'throw') {
  navigatorValue = { clipboard: { writeText: () => { throw new Error('sync clipboard blowup'); } } };
}
Object.defineProperty(globalThis, 'navigator', { value: navigatorValue, configurable: true });
const selection = {
  range: null, removedAll: false,
  removeAllRanges: function() { this.range = null; this.removedAll = true; },
  addRange: function(r) { this.range = r; },
};
global.window = { getSelection: () => {
  if (CFG.selection_throws) throw new Error('no selection');
  return selection;
} };
__SCRIPT__
let firstThrew = null;
try { listeners['click']({ currentTarget: button }); } catch (e) { firstThrew = String(e); }
function snapshot(extra) {
  const ta = global.__mounted || null;
  return Object.assign({
    threw: firstThrew,
    text: button.textContent,
    copied: global.__copied || null,
    selectedValue: global.__selectedValue || null,
    appended: created.some((el) => el.parentNode !== null),
    removedCount: removed.length,
    rangeOnCode: (selection.range || {}).node === code,
    first: {
      mounted: !!ta,
      readOnly: ta && ta.readOnly,
      tabIndex: ta && ta.tabIndex,
      ariaHidden: ta && ta.getAttribute ? ta.getAttribute('aria-hidden') : undefined,
    },
    mountedAfterSuccess: !!global.__mounted,
    buttonFocused: button.focused,
    taValue: ta ? ta.value : null,
  }, extra);
}
setTimeout(() => {
  const firstTa = global.__mounted || null;
  const first = {
    mounted: !!firstTa,
    readOnly: firstTa && firstTa.readOnly,
    tabIndex: firstTa && firstTa.tabIndex,
    ariaHidden: firstTa && firstTa.getAttribute ? firstTa.getAttribute('aria-hidden') : undefined,
    label: button.textContent,
  };
  if (!CFG.second_click_succeeds) {
    console.log(JSON.stringify(snapshot({ first })));
    process.exit(0);
  }
  clipboardOk = true;
  listeners['click']({ currentTarget: button });
  setTimeout(() => {
    console.log(JSON.stringify(snapshot({ first, afterLabel: button.textContent })));
    process.exit(0);
  }, 10);
}, 10);
"""
    out = _run_node(
        probe.replace(
            "__CFG__",
            json.dumps(
                {
                    "clipboard": clipboard,
                    "range_throws": range_throws,
                    "exec_command": exec_command,
                    "selection_throws": selection_throws,
                    "append_throws": append_throws,
                    "second_click_succeeds": second_click_succeeds,
                }
            ),
        ).replace("__SCRIPT__", script)
    )
    return json.loads(out)


def test_quick_start_copy_fallback_selects_text_when_clipboard_api_fails():
    """Regression #613: without navigator.clipboard (insecure origin)
    or on denial, the handler only swapped the button text to
    "Press Ctrl+C" but selected nothing — so Ctrl+C copied nothing
    and the page's main conversion path dead-ended. The fallback
    must select the #cmd contents before showing the hint."""
    data = _run_copy_probe(clipboard="missing", range_throws=True, exec_command=False)
    assert data["text"] == "Press Ctrl+C/Cmd+C"
    assert data["selectedValue"] == "cmd-text"
    assert data["appended"] is True
    assert data["removedCount"] == 0  # kept mounted so Ctrl+C copies from it


def test_quick_start_copy_uses_clipboard_api_when_available():
    """The happy path still uses navigator.clipboard and shows Copied."""
    data = _run_copy_probe(clipboard="ok")
    assert data["text"] == "Copied"
    assert data["copied"] == "cmd-text"


def test_quick_start_copy_fallback_textarea_is_readonly_and_cleaned_up() -> None:
    """Regression #1614: the kept fallback textarea was a bare editable
    control (in the tab order, focusable, typing overwrote the command)
    and a later clipboard-API success never removed it or returned
    focus to the button. It must be readOnly/tabIndex=-1 and the
    clipboard-success path must unmount any leftover #copy-ta."""
    data = _run_copy_probe(
        clipboard="deny",
        range_throws=True,
        exec_command=False,
        second_click_succeeds=True,
    )
    assert data["first"]["mounted"] is True
    assert data["first"]["readOnly"] is True
    assert data["first"]["tabIndex"] == -1
    assert data["first"]["ariaHidden"] == "true"
    assert data["first"]["label"] == "Press Ctrl+C/Cmd+C"
    assert data["mountedAfterSuccess"] is False
    assert data["removedCount"] >= 1
    assert data["buttonFocused"] is True
    assert data["afterLabel"] == "Copied"


def test_copy_handler_ignores_stale_completion_after_newer_click_1451() -> None:
    """Regression #1451: click #1's late rejection overwrote click #2's
    "Copied" label and forcibly re-selected. A sequence guard must make
    stale then/catch completions inert."""
    script = _script()
    probe = """
const listeners = {};
const button = { textContent: 'Copy', addEventListener: (ev, fn) => { listeners[ev] = fn; } };
const code = { innerText: 'cmd-text' };
global.document = {
  querySelector: () => button,
  getElementById: (id) => (id === 'cmd' ? code : null),
  createElement: (tag) => ({ tagName: tag, value: '', style: {}, select: function() {}, focus: function() {} }),
  createRange: () => ({ selectNodeContents: function(n) { this.node = n; } }),
  body: { appendChild: function() {}, removeChild: function() {} } };
let reject1 = null, resolve2 = null, n = 0, selected = false;
Object.defineProperty(globalThis, 'navigator', { value: { clipboard: { writeText: (t) => {
  n += 1;
  if (n === 1) return new Promise((res, rej) => { reject1 = rej; });
  return new Promise((res) => { resolve2 = res; });
} } }, configurable: true });
global.window = { getSelection: () => { selected = true; return { removeAllRanges: function() {}, addRange: function() {} }; } };
__SCRIPT__
listeners['click']({ currentTarget: button });
listeners['click']({ currentTarget: button });
setTimeout(() => {
  resolve2();
  setTimeout(() => {
    reject1(new Error('late failure from click 1'));
    setTimeout(() => {
      console.log(JSON.stringify({ text: button.textContent, selected }));
      process.exit(0);
    }, 20);
  }, 10);
}, 10);
"""
    out = _run_node(probe.replace("__SCRIPT__", script))
    data = json.loads(out)
    assert data["text"] == "Copied"
    assert data["selected"] is False


def test_landing_page_fonts_non_blocking_and_hero_decodes_async_1320():
    """Regression #1320: the Google Fonts stylesheet was a plain
    render-blocking stylesheet (first paint waited on a third-party
    round-trip) and the hero image (the LCP element) lacked an explicit
    decoding hint. The CSS must load via preload + onload swap with a
    noscript fallback, and the hero img must decode synchronously
    (decoding="sync") so it is painted in the frame it arrives."""
    html = PAGE.read_text(encoding="utf-8")
    font = "https://fonts.googleapis.com/css2?family=JetBrains+Mono"
    assert (
        f'<link rel="preload" as="style" href="{font}' in html
        and "onload=\"this.onload=null;this.rel='stylesheet'\"" in html
    )
    assert f'<noscript><link href="{font}' in html
    assert f'<link href="{font}' not in html.split("<noscript>")[0]
    img = re.search(r'<img src="assets/pascal-hero\.png"[^>]*>', html)
    assert img is not None
    assert 'decoding="sync"' in img.group(0)


def test_quick_start_copy_range_selection_shows_ctrl_c_hint():
    """Primary fallback path: Range selection succeeds, so the hint
    must appear (and the textarea legacy path must not run)."""
    data = _run_copy_probe(clipboard="missing")
    assert data["text"] == "Press Ctrl+C/Cmd+C"
    assert data["rangeOnCode"] is True
    assert data["appended"] is False  # primary path; no textarea created


def test_in_page_nav_section_targets_are_focusable_1669() -> None:
    """Regression #1669: in-page nav links target plain <section>s with
    no tabindex, so WebKit leaves sequential focus on the nav link after
    activation. Each destination must be focusable and suppress the
    whole-section focus ring."""
    html = PAGE.read_text(encoding="utf-8")
    for sid in ("why", "how", "start"):
        assert f'<section id="{sid}" tabindex="-1">' in html, sid
    assert "section:focus{outline:none}" in html


def test_landing_page_a11y_skip_link_live_region_and_focusable_pre_681():
    """Regression #681: three WCAG gaps — no skip link past the nav
    (2.4.1), copy feedback never announced (4.1.3), and scrollable
    diff/terminal <pre> regions not keyboard-focusable (2.1.1)."""
    html = PAGE.read_text(encoding="utf-8")
    # Skip link targets <main id="main"> and is the FIRST focusable element.
    # tabindex="-1" makes the target programmatically focusable so activating
    # the link actually moves keyboard focus past the header (#681 review).
    assert '<main id="main" tabindex="-1">' in html
    assert re.search(r'<a class="skip" href="#main">', html)
    body = html.split("<body>", 1)[1]
    # First focusable element in the document (before header/nav/links).
    assert body.lstrip().startswith('<a class="skip" href="#main">')
    assert ".skip:focus{" in html
    # Live region for copy status, wired to the button and updated by reset().
    status = re.search(
        r'<span id="copy-status"[^>]*aria-live="polite"[^>]*></span>', html
    )
    assert status is not None
    # Both scrollable pre regions are keyboard-focusable.
    assert re.search(r'<pre class="diff" tabindex="0">', html)
    assert re.search(r"<pre tabindex=\"0\"><code id=\"cmd\">", html)


def test_copy_status_live_region_announces_result_681():
    """#681: reset() must write the copy label into the aria-live status
    span so assistive tech hears Copied / Press Ctrl+C."""
    script = _script()
    probe = """
const listeners = {};
const code = { innerText: 'cmd-text' };
const status = { textContent: '' };
const button = { textContent: 'Copy', addEventListener: (ev, fn) => { listeners[ev] = fn; } };
global.document = {
  querySelector: () => button,
  getElementById: (id) => (id === 'cmd' ? code : (id === 'copy-status' ? status : null)),
  createRange: () => ({ selectNodeContents: function(n) { this.node = n; } }),
  body: { appendChild: function() {}, removeChild: function() {} },
};
Object.defineProperty(globalThis, 'navigator', { value: { clipboard: { writeText: (t) => Promise.resolve() } }, configurable: true });
global.window = { getSelection: () => ({ removeAllRanges: function() {}, addRange: function() {} }) };
__SCRIPT__
listeners['click']({ currentTarget: button });
setTimeout(() => {
  console.log(JSON.stringify({ text: button.textContent, status: status.textContent }));
  process.exit(0);
}, 10);
"""
    out = _run_node(probe.replace("__SCRIPT__", script))
    data = json.loads(out)
    assert data["text"] == "Copied"
    assert data["status"] == "Copied"


def test_mobile_nav_links_stay_visible_at_small_widths() -> None:
    """Regression #884: at ≤860px the in-page nav links (#why/#how/
    #start) were `display:none` — removed from tab order and the AT —
    leaving only the GitHub link in the Primary landmark and no
    menu/disclosure replacement. The section links must stay visible
    at small widths (the header wraps instead)."""
    html = PAGE.read_text(encoding="utf-8")
    mobile = re.search(r"@media \(max-width:860px\)\{(.*?)\n\}", html, re.S)
    assert mobile is not None
    block = re.sub(r"/\*.*?\*/", "", mobile.group(1), flags=re.S)
    assert "display:none" not in block.replace(" ", "")
    # The header must be allowed to wrap so links + brand coexist.
    # Scope wrap to the header.top rule itself — other rules also use
    # flex-wrap:wrap and satisfied the old global substring check (#1548).
    header_rule = re.search(r"header\.top\{([^}]*)\}", html)
    assert header_rule is not None
    assert "display:flex" in header_rule.group(1).replace(" ", "")
    assert "flex-wrap:wrap" in header_rule.group(1).replace(" ", "")
    # The three section links live in the Primary nav and their anchor
    # targets must actually exist in the page (#1548).
    for anchor in ('href="#why"', 'href="#how"', 'href="#start"'):
        assert anchor in html
    for target in ('id="why"', 'id="how"', 'id="start"', 'id="top"'):
        assert target in html


def test_quick_start_sets_webhook_secret_before_starting_server_328() -> None:
    """Regression #328: the landing-page quick-start copied .env.example
    to .env and immediately ran delivery.server, which exits 1 with
    'GITHUB_WEBHOOK_SECRET is required' because .env.example ships the
    secret empty. The block must include a fill-in step between the copy
    and the server start."""
    html = PAGE.read_text(encoding="utf-8")
    match = re.search(r'<code id="cmd">(.*?)</code>', html, re.S)
    assert match is not None
    code = match.group(1)
    lines = [line.strip() for line in code.splitlines() if line.strip()]
    copy_at = lines.index("cp .env.example .env")
    start_at = lines.index("python -m delivery.server")
    between = lines[copy_at + 1 : start_at]
    assert between, "no step between copying .env.example and starting the server"
    assert any("GITHUB_WEBHOOK_SECRET" in line for line in between), between
    assert any(
        word in " ".join(between).lower() for word in ("edit", "set", "fill", "replace")
    ), between


def test_copy_fallback_failure_shows_failure_label() -> None:
    """Regression #881: if Range selection throws AND the textarea
    fallback throws (e.g. appendChild blocked), selectCmd() returns
    false and the caller only reset for true/'kept' — the button
    stayed "Copy" with no feedback. The false return must show the
    same failure label/reset as the catch path."""
    data = _run_copy_probe(
        clipboard="missing",
        range_throws=True,
        exec_command=False,
        selection_throws=True,
        append_throws=True,
    )
    assert data["threw"] is None
    assert data["text"] == "Press Ctrl+C/Cmd+C"


def test_copy_sync_clipboard_throw_routes_to_selection_fallback() -> None:
    """Regression #881: a synchronous throw from
    navigator.clipboard.writeText must route into the same .catch
    selection fallback instead of propagating out of the handler
    (skipping the fallback entirely, label stuck on "Copy")."""
    data = _run_copy_probe(clipboard="throw", range_throws=True, exec_command=False)
    assert data["threw"] is None
    assert data["text"] == "Press Ctrl+C/Cmd+C"
    assert data["taValue"] == "cmd-text"


def test_theme_color_meta_matches_light_and_dark_schemes_1560():
    """Regression #1560: the page ships a light default scheme with a
    dark media override, but declared only the dark theme-color, tinting
    mobile browser chrome wrong for light visitors. Both schemes must
    have a media-scoped theme-color matching their --bg token."""
    html = PAGE.read_text(encoding="utf-8")
    assert (
        '<meta name="theme-color" content="#f4f8fa" '
        'media="(prefers-color-scheme: light)">' in html
    )
    assert (
        '<meta name="theme-color" content="#050816" '
        'media="(prefers-color-scheme: dark)">' in html
    )
    assert '<meta name="theme-color" content="#050816">' not in html


def test_quick_start_terminal_clears_copy_button_on_small_widths():
    """Regression #1667: the Copy button (top:10px, ~28px tall) overlapped
    line 1 of the quick-start terminal below ~557px viewports. The small
    screen media block must pad the terminal pre to clear the button."""
    html = PAGE.read_text(encoding="utf-8")
    block = re.search(r"@media \(max-width:860px\)\{(.*?)\n\}", html, re.S)
    assert block is not None
    body = block.group(1)
    rule = re.search(r"\.term pre\{([^}]*)\}", body)
    assert rule is not None, "missing .term pre override in the <=860px block"
    pad = re.search(r"padding-top:\s*(\d+)px", rule.group(1))
    assert pad is not None
    # Copy button bottom edge is ~38px from the block top; line 1 must
    # start below it.
    assert int(pad.group(1)) >= 40


def test_hero_ships_responsive_webp_variants_with_png_fallback():
    """Regression #1668: the hero was a fixed 1200w/133KB PNG at every
    viewport. It must be a <picture> with 600w/1200w WebP sources and
    sizes, with the PNG kept as fallback (og:image stays on the PNG)."""
    html = PAGE.read_text(encoding="utf-8")
    root = PAGE.parent
    picture = re.search(
        r"<figure class=\"banner\">\s*<picture>(.*?)</picture>", html, re.S
    )
    assert picture is not None, "hero must be wrapped in <picture>"
    inner = picture.group(1)
    source = re.search(r"<source[^>]*>", inner)
    assert source is not None
    srcset = re.search(r'srcset="([^"]*)"', source.group(0)).group(1)
    assert "pascal-hero-600.webp 600w" in srcset
    assert "pascal-hero-1200.webp 1200w" in srcset
    assert 'sizes="' in source.group(0)
    assert 'src="assets/pascal-hero.png"' in inner

    # The referenced WebP files must exist, at the declared widths, and
    # be real WebP (RIFF....WEBP). Dimensions are read from the VP8
    # start code (width/height little-endian at bytes 26..30) or VP8X
    # canvas (bytes 24..30), with no image library dependency.
    def webp_size(data: bytes) -> tuple[int, int]:
        assert data[:4] == b"RIFF" and data[8:12] == b"WEBP"
        chunk = data[12:16]
        if chunk == b"VP8 ":
            assert data[23:26] == b"\x9d\x01\x2a"
            return (
                int.from_bytes(data[26:28], "little") & 0x3FFF,
                int.from_bytes(data[28:30], "little") & 0x3FFF,
            )
        if chunk == b"VP8X":
            return (
                1 + int.from_bytes(data[24:27], "little"),
                1 + int.from_bytes(data[27:30], "little"),
            )
        raise AssertionError(f"unexpected WebP chunk {chunk!r}")

    for name, width in (
        ("pascal-hero-600.webp", 600),
        ("pascal-hero-1200.webp", 1200),
    ):
        path = root / "assets" / name
        assert path.exists(), name
        w, h = webp_size(path.read_bytes())
        assert (w, h) == (width, width // 2), (name, w, h)
    # og:image stays on the raster PNG for social crawlers.
    assert (
        'property="og:image" content="https://pascal.alexyy.com/assets/pascal-hero.png"'
        in html
    )


def _relative_luminance(hex_color: str) -> float:
    value = hex_color.lstrip("#")
    channels = [int(value[i : i + 2], 16) / 255 for i in (0, 2, 4)]

    def linear(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (linear(c) for c in channels)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast_ratio(a: str, b: str) -> float:
    la, lb = _relative_luminance(a), _relative_luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def test_light_mode_step_counter_contrast_meets_wcag_aa_575():
    """Regression #575: the light-scheme --accent2 (#059669) used for the
    "How a review happens" step counters on the light --bg (#f4f8fa) was
    3.53:1 — below the 4.5:1 AA floor for 13px text. The light token must
    clear 4.5:1; the dark-scheme pairing is unchanged."""
    html = PAGE.read_text(encoding="utf-8")
    light = re.search(r"--accent2:(#[0-9a-fA-F]{6});", html)
    assert light is not None
    assert _contrast_ratio(light.group(1), "#f4f8fa") >= 4.5
    # The step counters still use the token (the fix is the token, not
    # dropping the colour).
    assert (
        ".flow li::before{content:counter(s);display:block;font:500 13px var(--mono);color:var(--accent2)"
        in html
    )


def test_social_share_meta_declares_image_details_and_twitter_fields():
    """Regression #1670: og:image carried no alt/dimensions/type and only
    twitter:card existed, so shared links had no alt text and crawlers got
    no declared image size."""
    html = PAGE.read_text(encoding="utf-8")
    head = html.split("</head>", 1)[0]
    for prop in (
        'property="og:image:type" content="image/png"',
        'property="og:image:width" content="1200"',
        'property="og:image:height" content="600"',
        'property="og:image:alt" content="Pascal, the project’s hero image featuring a dog"',
        'name="twitter:card" content="summary_large_image"',
        'name="twitter:title" content="Pascal – Precision-first AI code review"',
        'name="twitter:image" content="https://pascal.alexyy.com/assets/pascal-hero.png"',
        'name="twitter:image:alt" content="Pascal, the project’s hero image featuring a dog"',
    ):
        assert prop in head, prop
    # Descriptions must carry real text, and the image alts must match
    # the on-page hero alt rather than merely declaring the tag.
    for name in ("og:description", "twitter:description"):
        meta = (
            re.search(rf'<meta property="{name}" content="([^"]*)"', head)
            if name.startswith("og:")
            else re.search(rf'<meta name="{name}" content="([^"]*)"', head)
        )
        assert meta and meta.group(1).strip(), name
    hero = re.search(r'<img [^>]*src="assets/pascal-hero\.png"[^>]*alt="([^"]*)"', html)
    assert hero, "hero image alt missing"
    assert f'property="og:image:alt" content="{hero.group(1)}"' in head
    assert f'name="twitter:image:alt" content="{hero.group(1)}"' in head
