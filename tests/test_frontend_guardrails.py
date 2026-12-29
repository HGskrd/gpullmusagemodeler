"""Static and runtime guardrails for frontend JavaScript, templates, and assets.

Prevents recurring regressions across the presentation surface:
- JS syntax errors and Temporal Dead Zone / use-before-define crashes (e.g. 4bf0ba9)
- Broken Jinja2 syntax, dead HTMX routes, or invalid url_for endpoints
- Stale unversioned CSS/JS URLs on any rendered page (3820dd6)
- CSP-violating eval / external CDN regressions
- Drift between Python fmt_num and live JS slider formatting (ba01afe)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from app_factory import create_test_app
from werkzeug.exceptions import HTTPException

from presentation.formatting import fmt_num

REPO_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = REPO_ROOT / "static"
TEMPLATES_DIR = REPO_ROOT / "templates"

_NODE = shutil.which("node")
_IN_CI = bool(os.environ.get("CI"))


def _require_node() -> str:
    if _NODE is None:
        if _IN_CI:
            pytest.fail("node runtime is required in CI for frontend JS guardrails")
        pytest.skip("node runtime required for JS checks")
    return _NODE


_DOM_SANDBOX_JS = r"""
const fs = require("fs");
const vm = require("vm");

const makeEl = () => ({
  style: {},
  dataset: {},
  classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
  addEventListener() {},
  removeEventListener() {},
  querySelector() { return makeEl(); },
  querySelectorAll() { return []; },
  closest() { return null; },
  getAttribute() { return null; },
  setAttribute() {},
  removeAttribute() {},
  appendChild() {},
  replaceChildren() {},
  remove() {},
  insertAdjacentHTML() {},
  scrollIntoView() {},
  getBoundingClientRect() { return { top: 0, left: 0, width: 0, height: 0 }; },
  textContent: "",
  innerHTML: "",
  value: "",
  hidden: false,
  disabled: false,
  open: false,
  checked: false,
  offsetWidth: 0,
  offsetHeight: 0,
  tagName: "DIV",
});

function createSandbox(pathname) {
  const sandbox = {
    addEventListener() {},
    removeEventListener() {},
    scrollTo() {},
    scrollY: 0,
    innerWidth: 1280,
    innerHeight: 800,
    matchMedia: () => ({ matches: false, addEventListener() {}, removeEventListener() {} }),
    getComputedStyle: () => ({ getPropertyValue: () => "" }),
    document: {
      querySelector: () => makeEl(),
      querySelectorAll: () => [],
      getElementById: () => makeEl(),
      addEventListener() {},
      removeEventListener() {},
      body: makeEl(),
      documentElement: makeEl(),
      createElement: () => makeEl(),
      readyState: "complete",
    },
    location: {
      pathname: pathname || "/",
      search: "",
      hash: "",
      href: "http://localhost" + (pathname || "/"),
    },
    navigator: { clipboard: { writeText: () => Promise.resolve() } },
    history: { replaceState() {}, pushState() {} },
    localStorage: { getItem() { return null; }, setItem() {}, removeItem() {} },
    sessionStorage: { getItem() { return null; }, setItem() {}, removeItem() {} },
    fetch: () => Promise.resolve({
      ok: true,
      status: 200,
      json: () => Promise.resolve({ meta: {}, catalog: { gpus: {}, models: {} }, visitors: [] }),
      text: () => Promise.resolve(""),
    }),
    URL,
    URLSearchParams,
    Intl,
    Date,
    Math,
    JSON,
    console,
    setTimeout: () => 0,
    clearTimeout() {},
    setInterval: () => 0,
    clearInterval() {},
    requestAnimationFrame: () => 0,
    ResizeObserver: class { observe() {} disconnect() {} },
    IntersectionObserver: class { observe() {} disconnect() {} },
    CustomEvent: class {},
    Event: class {},
    HTMLElement: class {},
    echarts: { init: () => ({ setOption() {}, resize() {}, on() {}, dispose() {} }) },
    htmx: { on() {}, process() {}, ajax() {} },
    renderEcon() {},
    initEcon() {},
  };
  sandbox.window = sandbox;
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  return sandbox;
}

const payload = JSON.parse(process.argv[1]);
const sandbox = createSandbox(payload.pathname);
const ctx = vm.createContext(sandbox);
for (const preload of payload.preloads || []) {
  const code = fs.readFileSync(preload, "utf8");
  vm.runInContext(code, ctx, { filename: preload });
}
vm.runInContext(payload.code, ctx, { filename: payload.filename });
"""


def _static_js_files() -> list[Path]:
    return sorted(p for p in STATIC_DIR.rglob("*.js") if "vendor" not in p.parts)


def _inline_template_scripts() -> list[tuple[Path, int, str]]:
    found: list[tuple[Path, int, str]] = []
    for template in sorted(TEMPLATES_DIR.rglob("*.html")):
        source = template.read_text(encoding="utf-8")
        for idx, match in enumerate(
            re.finditer(r"<script(?:\s[^>]*)?>(.*?)</script>", source, re.S)
        ):
            body = match.group(1).strip()
            if not body:
                continue
            # Replace Jinja interpolations with benign JS tokens for syntax/init checks.
            cleaned = re.sub(r"\{\{.*?\}\}", "0", body, flags=re.S)
            cleaned = re.sub(r"\{%.*?%\}", "", cleaned, flags=re.S)
            found.append((template, idx, cleaned))
    return found


def test_all_static_js_files_have_valid_syntax_and_no_csp_sinks():
    node = _require_node()
    files = _static_js_files()
    assert files, "expected non-vendor JS files under static/"
    check_js = (
        "const fs = require('fs'), vm = require('vm');"
        "for (const f of JSON.parse(process.argv[1])) {"
        "  new vm.Script(fs.readFileSync(f, 'utf8'), { filename: f });"
        "}"
    )
    subprocess.run(
        [node, "-e", check_js, json.dumps([str(p) for p in files])],
        check=True,
        capture_output=True,
        text=True,
    )
    forbidden = re.compile(r"\b(?:eval\s*\(|new\s+Function\s*\(|document\.write\s*\()")
    for path in files:
        source = path.read_text(encoding="utf-8")
        match = forbidden.search(source)
        assert match is None, f"CSP-unsafe JS sink {match.group(0)!r} in {path}"


def test_inline_template_scripts_parse_and_initialize_without_tdz_or_reference_errors():
    node = _require_node()
    scripts = _inline_template_scripts()
    assert scripts, "expected inline scripts in templates/"
    admin_preloads = [
        str(STATIC_DIR / "admin" / "admin.js"),
        str(STATIC_DIR / "admin" / "insights.js"),
    ]
    for template, idx, code in scripts:
        rel = template.relative_to(REPO_ROOT).as_posix()
        preloads = admin_preloads if rel.startswith("templates/admin/") else []
        payload = {
            "pathname": "/admin/snapshots" if rel == "templates/admin.html" else "/",
            "preloads": preloads,
            "code": code,
            "filename": f"{rel}#script-{idx}",
        }
        result = subprocess.run(
            [node, "-e", _DOM_SANDBOX_JS, json.dumps(payload)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"{rel}#script-{idx} failed to initialize:\n{result.stderr}"


def test_python_and_js_fmt_num_stay_aligned():
    node = _require_node()
    samples = [0, 1, 42, 999, 1_000, 1_500, 131_072, 1_048_576, 31_795_800_000, 1_000_000_000_000]
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    match = re.search(r"function formatLiveValue\(slider, raw\)\s*\{.*?\n\}", app_js, re.S)
    assert match is not None, "formatLiveValue not found in static/app.js"
    script = (
        match.group(0)
        + "\nconst samples = JSON.parse(process.argv[1]);"
        + "\nconsole.log(JSON.stringify(samples.map(v => formatLiveValue({dataset:{liveFormat:'fmt_num'}}, v))));"
    )
    result = subprocess.run(
        [node, "-e", script, json.dumps(samples)],
        check=True,
        capture_output=True,
        text=True,
    )
    js_values = json.loads(result.stdout)
    py_values = [fmt_num(v) for v in samples]
    assert js_values == py_values, f"fmt_num drift: py={py_values} vs js={js_values}"


def test_all_templates_compile_and_static_routes_and_endpoints_resolve():
    app = create_test_app()
    endpoints = {rule.endpoint for rule in app.url_map.iter_rules()}
    adapter = app.url_map.bind("localhost")
    templates = sorted(TEMPLATES_DIR.rglob("*.html"))
    assert templates

    forbidden_cdn = re.compile(
        r"fonts\.googleapis\.com|cdn\.jsdelivr\.net|unpkg\.com|cdnjs\.cloudflare\.com"
    )
    static_url_for = re.compile(r"url_for\(\s*['\"]([a-zA-Z0-9_.]+)['\"]\s*(?:,|\))")
    hx_attr = re.compile(r'hx-(get|post|put|delete|patch)="([^"]+)"')

    for template in templates:
        rel = template.relative_to(REPO_ROOT).as_posix()
        source = template.read_text(encoding="utf-8")
        # 1. Valid Jinja2 syntax
        app.jinja_env.parse(source)
        # 2. No external CDN dependencies or HTMX eval expressions
        assert forbidden_cdn.search(source) is None, f"external CDN reference in {rel}"
        assert "keyup[key==" not in source, f"eval-requiring HTMX filter in {rel}"
        # 3. Every static url_for endpoint exists
        for ep_match in static_url_for.finditer(source):
            endpoint = ep_match.group(1)
            assert endpoint in endpoints, f"unknown endpoint {endpoint!r} in {rel}"
        # 4. Every static hx-* URL matches a registered Flask route and method
        for method, raw_url in hx_attr.findall(source):
            if "{{" in raw_url or "{%" in raw_url:
                continue
            path = raw_url.split("?", 1)[0]
            try:
                adapter.match(path, method=method.upper())
            except HTTPException as exc:
                pytest.fail(f"unmatched {method.upper()} {raw_url!r} in {rel}: {exc}")


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/use-cases",
        "/frontier",
        "/explainer",
        "/econ/",
        "/econ/dashboard",
        "/econ/brief",
        "/econ/flow",
        "/econ/supply",
    ],
)
def test_rendered_pages_version_every_static_asset_and_never_render_nan(path: str):
    app = create_test_app()
    client = app.test_client()
    response = client.get(path)
    assert response.status_code == 200, path
    html = response.get_data(as_text=True)

    # Every /static/*.css or /static/*.js reference must carry a valid content hash.
    asset_refs = re.findall(r'(?:href|src)="(/static/[^"]+\.(?:css|js)(?:\?[^"]*)?)"', html)
    assert asset_refs, f"no static assets found on {path}"
    for ref in asset_refs:
        parsed = urlsplit(ref)
        versions = parse_qs(parsed.query).get("v")
        assert versions and re.fullmatch(r"[0-9a-f]{16}", versions[0]), (
            f"unversioned static asset {ref!r} on {path}"
        )
        asset_resp = client.get(ref)
        assert asset_resp.status_code == 200, f"missing asset {ref!r} on {path}"
        expected = sha256(asset_resp.data).hexdigest()[:16]
        assert versions[0] == expected, f"stale asset hash for {ref!r} on {path}"

    # Strip <script> blocks before checking visible HTML for leaked NaN tokens.
    visible_html = re.sub(r"<script\b[^>]*>.*?</script>", "", html, flags=re.S | re.I)
    assert re.search(r">\s*NaN\s*<|\bNaN\s*(?:tok|GB|ms|%|/day|\$)", visible_html) is None, (
        f"raw NaN leaked into visible HTML on {path}"
    )
