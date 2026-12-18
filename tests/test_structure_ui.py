"""Execute asynchronous UI paths without network or browser timing dependence."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node executes the UI code")


def run_js(source):
    subprocess.run(["node", "-e", source], capture_output=True, text=True, check=True, timeout=10)


def test_latest_chart_request_owns_rendering_and_mutations_invalidate_pending_requests():
    refresh = (ROOT / "static/planner/chart-controller.js").read_text()
    users = (ROOT / "static/planner/users.js").read_text()
    run_js(
        """
const assert = require('node:assert/strict');
const pending = [], rendered = [], handlers = {};
const document = {getElementById: () => ({}), addEventListener: (n,f) => handlers[n] = f};
const withTabUrl = x => x, requestHeaders = () => ({}), renderChart = x => rendered.push(x);
const urls = [];
const fetch = url => { urls.push(url); return new Promise(resolve => pending.push(resolve)); };
const flush = () => new Promise(resolve => setImmediate(resolve));
"""
        + refresh
        + users
        + """
(async () => {
  refreshChart();
  userView.targetOn = true;
  refreshUserTarget();
  assert.deepEqual(urls, ['/api/chart-data', '/api/chart-data?user_target=50']);
  assert.equal(chartRequestUrl('/mode'), '/mode?user_target=50');
  pending[1]({ok:true, json:async () => 'new'}); await flush();
  pending[0]({ok:true, json:async () => 'old'}); await flush();
  assert.deepEqual(rendered, ['new']);
  refreshChart(); handlers['htmx:beforeRequest']();
  pending[2]({ok:true, json:async () => 'before mutation'}); await flush();
  assert.deepEqual(rendered, ['new']);
})().catch(error => {console.error(error); process.exitCode = 1;});
"""
    )


def test_failed_admin_load_reveals_error_and_removes_loading_indicator():
    source = (ROOT / "static/admin/admin.js").read_text()
    run_js(
        """
const assert = require('node:assert/strict');
const content = {hidden:true}, loading = {remove() {this.removed = true;}};
const window = {};
const document = {createElement:()=>({}),addEventListener:()=>{},getElementById: id => ({content, loading})[id]};
const fetch = () => Promise.reject(new Error('offline'));
let rendered = false;
"""
        + source
        + """
window.UI.start(() => {rendered = true;});
setImmediate(() => {
  assert.equal(content.hidden, false);
  assert.equal(loading.removed, true);
  assert.equal(rendered, false);
});
"""
    )


def test_admin_final_placements_count_people_once_and_exclude_unknown_fit():
    source = (ROOT / "static/admin/insights.js").read_text()
    run_js(
        """
const assert = require('node:assert/strict');
const window = {};
const UI = {fmt: String, esc: String, shortGpu: String, shortModel: String,
            pct: n => Math.round(n * 100) + "%"};
const output = {};
const document = {getElementById: () => output};
"""
        + source
        + """
const visit = fits => ({final: {models: [
  {key: 'm', gpu: 'A100', qty: 2, fits},
  {key: 'other', gpu: null, qty: 0, fits: false}
]}});
const visitors = [{id:'a', sessions:[visit(false), visit(true)]},
                  {id:'b', sessions:[visit(null)]}];
const rows = window.Insights.placements(visitors);
assert.deepEqual(rows.map(p => [p.gpu, p.qty]), Array(3).fill(['A100', 2]));
window.Insights.failures(visitors);
assert.ok(output.innerHTML.includes("<td>m</td><td>A100</td><td>2</td><td>1</td><td>50%</td>"));
"""
    )
