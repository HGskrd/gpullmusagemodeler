/* Planner bootstrap and HTMX lifecycle for the planner and use-case library. */
let chart = null;
let lastChartData = null;
const colorSchemeQuery = matchMedia('(prefers-color-scheme:dark)');
const FAST_HTMX_MS = 10;
if (window.htmx) {
  htmx.config.defaultSettleDelay = FAST_HTMX_MS;
}

/* Keep page scroll stable across HTMX swaps of #main-content.
 * Without this, replacing the whole config section re-anchors the scroll
 * near the top of that container and jumps the user around as they
 * tweak sliders. */
let _savedScrollY = null;
let _focusRestore = null;
function rememberScroll() { _savedScrollY = window.scrollY; }
function restoreScroll() {
  if (_savedScrollY == null) return;
  const y = _savedScrollY;
  _savedScrollY = null;
  window.scrollTo({ top: y, left: 0, behavior: 'auto' });
}
function hydrateHtmx(root) {
  if (root && window.htmx) htmx.process(root);
}

/* Live slider-to-display mirroring. Sliders POST on `change` (release); while
 * dragging, the `input` event updates the element at `data-live-target` so the
 * user sees the value move without a round-trip per frame.
 *
 * Attributes on the slider:
 *   data-live-target   CSS selector for the element to update
 *   data-live-scale    Multiplier applied to slider value before display (default 1)
 *   data-live-decimals Decimal places (default 0)
 *   data-live-suffix   Appended to the formatted number (default "")
 *   data-live-zero     Word shown instead of 0, e.g. "auto"
 *   data-live-format   "fmt_num" or "log2-tok" — special formatters
 */
function formatLiveValue(slider, raw) {
  if (raw === 0 && slider.dataset.liveZero) return slider.dataset.liveZero;
  const fmt = slider.dataset.liveFormat;
  if (fmt === 'log2-tok') {
    return Math.round(Math.pow(2, raw)).toLocaleString();
  }
  if (fmt === 'fmt_num') {
    // Mirror of the server-side fmt_num Jinja filter — keep units and
    // decimals identical so live slider labels match re-rendered HTML.
    const v = Number(raw);
    if (v >= 1e9) return (v / 1e9).toFixed(1) + 'B';
    if (v >= 1e6) return (v / 1e6).toFixed(1) + 'M';
    if (v >= 1e3) return (v / 1e3).toFixed(1) + 'k';
    return String(Math.trunc(v));
  }
  const scale = Number(slider.dataset.liveScale || 1);
  const decimals = Number(slider.dataset.liveDecimals || 0);
  const suffix = slider.dataset.liveSuffix || '';
  return (raw * scale).toFixed(decimals) + suffix;
}

function writeLiveValue(target, text) {
  if (!target) return;
  if (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA') {
    target.value = text;
  } else {
    target.textContent = text;
  }
}

function bindLiveSliders(root) {
  (root || document).querySelectorAll('input[type="range"][data-live-target]').forEach(slider => {
    if (slider._liveBound) return;
    slider._liveBound = true;
    slider.addEventListener('input', () => {
      const target = document.querySelector(slider.dataset.liveTarget);
      writeLiveValue(target, formatLiveValue(slider, Number(slider.value)));
    });
  });
}

/* A slider's typed value moves the slider, which clamps it to the scale and saves it. */
document.addEventListener('change', e => {
  const field = e.target.closest?.('[data-slider-value]');
  if (!field) return;
  const slider = document.querySelector(field.dataset.sliderValue);
  const zero = slider.dataset.liveZero;
  const text = field.value.trim();
  // "16,384" is thousands, "0,9" a decimal comma; a typed unit is ignored.
  const number = text.replace(/,(?=\d{3}\b)/g, '').replace(',', '.').replace(/[^\d.-]/g, '');
  const typed = zero && text.toLowerCase() === zero.toLowerCase() ? 0 : Number(number || NaN);
  const before = slider.value;
  if (Number.isFinite(typed)) slider.value = Math.round(typed / Number(slider.dataset.liveScale || 1));
  field.value = formatLiveValue(slider, Number(slider.value));
  if (slider.value !== before) slider.dispatchEvent(new Event('change', { bubbles: true }));
});

/* Red is for failures; pass 'info' when the action worked. */
function showToast(message, tone = '') {
  const toast = document.getElementById('toast');
  if (!toast || !message) return;
  toast.textContent = message;
  toast.className = `toast ${tone}`.trim();
  toast.hidden = false;
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => { toast.hidden = true; }, 3200);
}

function markFastRemove(source) {
  const trigger = source?.closest?.('[data-fast-remove]');
  const card = trigger?.closest?.('[data-fast-card]');
  if (!card) return;
  card.dataset.fastRemoving = 'true';
  card.dataset.fastDisplay = card.style.display || '';
  card.style.display = 'none';
  card.style.pointerEvents = 'none';
}

function restoreFastRemove(source) {
  const trigger = source?.closest?.('[data-fast-remove]');
  const card = trigger?.closest?.('[data-fast-card]');
  if (!card || card.dataset.fastRemoving !== 'true') return;
  delete card.dataset.fastRemoving;
  card.style.display = card.dataset.fastDisplay || '';
  delete card.dataset.fastDisplay;
  card.style.pointerEvents = '';
}

function applyOobSwaps(fragment) {
  fragment.querySelectorAll('[hx-swap-oob]').forEach(node => {
    const id = node.id;
    const swap = node.getAttribute('hx-swap-oob');
    const current = id ? document.getElementById(id) : null;
    const replacement = node.cloneNode(true);
    replacement.removeAttribute('hx-swap-oob');
    node.remove();
    if (!current || swap !== 'outerHTML') return;
    current.replaceWith(replacement);
    hydrateHtmx(replacement);
  });
}

function replaceHtml(target, html) {
  if (!target) return;
  if (target.id === 'main-content') invalidateChartModeCache();
  rememberScroll();
  const tpl = document.createElement('template');
  tpl.innerHTML = html;
  applyOobSwaps(tpl.content);
  target.replaceChildren(tpl.content);
  hydrateHtmx(target);
  bindLiveSliders(target);
  restoreScroll();
}

function syncCurrentTabState() {
  return fetch(withTabUrl('/session/sync'), {
    headers: requestHeaders({ 'HX-Request': 'true' }),
  }).then(async r => {
    const text = await r.text();
    if (!r.ok) throw new Error(text || `Request failed (${r.status})`);
    replaceHtml(document.getElementById('main-content'), text);
  });
}

/* After HTMX swap, refresh chart */
document.body.addEventListener('plannerNotice', event => showToast(event.detail.message));
document.body.addEventListener('refreshChart', () => {
  refreshChart();
});

document.body.addEventListener('htmx:configRequest', e => {
  e.detail.headers['X-Tab-ID'] = currentTabId();
});

document.body.addEventListener('htmx:beforeRequest', e => {
  const source = e.detail.elt;
  if (source && source.matches?.('button,input,select,a')) {
    _focusRestore = {
      id: source.id || '',
      ariaLabel: source.getAttribute('aria-label') || '',
      post: source.getAttribute('hx-post') || '',
      text: (source.textContent || '').trim(),
    };
  }
  markFastRemove(source);
});

document.body.addEventListener('htmx:beforeSwap', e => {
  if (e.detail.target && e.detail.target.id === 'main-content') {
    rememberScroll();
  }
});

document.body.addEventListener('htmx:afterSwap', e => {
  if (e.detail.target.id === 'main-content') {
    invalidateChartModeCache();
    closePicker();
    restoreScroll();
    if (_focusRestore) {
      const controls = Array.from(document.querySelectorAll('button,input,select,a'));
      const match = (_focusRestore.id && document.getElementById(_focusRestore.id)) || controls.find(control => {
        const sameAction = !_focusRestore.post || control.getAttribute('hx-post') === _focusRestore.post;
        const sameName = _focusRestore.ariaLabel
          ? control.getAttribute('aria-label') === _focusRestore.ariaLabel
          : (control.textContent || '').trim() === _focusRestore.text;
        return sameAction && sameName;
      });
      match?.focus();
      _focusRestore = null;
    }
  }
  bindLiveSliders(e.detail.target || document);
});

document.body.addEventListener('htmx:responseError', e => {
  restoreFastRemove(e.detail.elt);
  let message = `Request failed (${e.detail.xhr.status})`;
  try {
    const data = JSON.parse(e.detail.xhr.responseText);
    if (data && data.error) message = data.error;
  } catch {}
  showToast(message);
});

document.body.addEventListener('htmx:sendError', e => {
  restoreFastRemove(e.detail.elt);
});

document.body.addEventListener('htmx:timeout', e => {
  restoreFastRemove(e.detail.elt);
});

function onColorSchemeChange() {
  if (lastChartData) renderChart(lastChartData);
}
if (colorSchemeQuery.addEventListener) {
  colorSchemeQuery.addEventListener('change', onColorSchemeChange);
} else if (colorSchemeQuery.addListener) {
  colorSchemeQuery.addListener(onColorSchemeChange);
}

window.addEventListener('resize', () => {
  positionPicker(openPicker);
  if (chart && chartRerenderOnResize && lastChartData) renderChart(lastChartData);
  else if (chart) chart.resize();
});

/* Initial tab-state load */
document.addEventListener('DOMContentLoaded', () => {
  bindLiveSliders(document);
  /* Pages without the calculator config panel (e.g. use cases) load this
   * file for shared wiring only — skip the tab-state sync and chart fetch. */
  if (!document.getElementById('main-content')) return;
  const panel = document.getElementById('main-content');
  panel.inert = true;
  panel.setAttribute('aria-busy', 'true');
  syncCurrentTabState()
    .then(() => { panel.inert = false; panel.removeAttribute('aria-busy'); refreshChart(); })
    .catch(error => {
      console.error(error);
      const message = document.createElement('p');
      message.setAttribute('role', 'alert');
      message.textContent = 'Could not load this tab’s scenario. Reload the page to retry.';
      panel.before(message);
    });
});

/* ── Disclosures that survive re-renders ─────────────────────────────────
 * Every edit re-renders #main-content, which would snap open <details> shut
 * mid-task (e.g. "Change setup" on a model card). Remember them by key. */
const _openDetails = new Set();
document.addEventListener('click', e => {
  if (!e.target.closest('a[href="#economic-impact"]')) return;
  const fold = document.querySelector('details.econ-fold');
  if (fold) fold.open = true;
});
document.addEventListener('toggle', e => {
  const el = e.target;
  if (!(el instanceof HTMLDetailsElement) || !el.dataset.persistKey) return;
  if (el.open) _openDetails.add(el.dataset.persistKey);
  else _openDetails.delete(el.dataset.persistKey);
}, true);
document.body.addEventListener('htmx:afterSwap', () => {
  document.querySelectorAll('details[data-persist-key]').forEach(el => {
    if (_openDetails.has(el.dataset.persistKey)) el.open = true;
  });
});

/* ── Model row details (▸) ───────────────────────────────────────────────
 * Each row's full-width detail line opens in place; which ones are open is
 * remembered across the HTMX re-render that follows every edit. */
const _openRows = new Set();
document.addEventListener('click', e => {
  const btn = e.target.closest('.mr-more');
  if (!btn) return;
  const id = btn.dataset.more;
  const row = document.getElementById(id);
  if (!row) return;
  row.hidden = !row.hidden;
  btn.setAttribute('aria-expanded', String(!row.hidden));
  btn.textContent = row.hidden ? '▸' : '▾';
  if (row.hidden) _openRows.delete(id); else _openRows.add(id);
});
document.body.addEventListener('htmx:afterSwap', () => {
  _openRows.forEach(id => {
    const row = document.getElementById(id);
    const btn = document.querySelector(`.mr-more[data-more="${id}"]`);
    if (row && btn) { row.hidden = false; btn.setAttribute('aria-expanded', 'true'); btn.textContent = '▾'; }
  });
});

/* Layout dropdown (models with many layouts): post the chosen tp/pp/dp to the
 * same /model/strat route the layout buttons use. */
document.addEventListener('change', e => {
  const sel = e.target.closest('select[data-layout-select]');
  if (!sel || !window.htmx) return;
  const [tp, pp, dp] = sel.value.split(',');
  htmx.ajax('POST', '/model/strat', {
    target: '#main-content',
    values: { panel: sel.dataset.panel, uid: sel.dataset.uid, phase: sel.dataset.phase, tp, pp, dp },
  });
});

/* Pool machine shape: "Compare shapes" show/hide, kept across re-renders. */
(function () {
  let open = false;
  try { open = localStorage.getItem('pmGrid') === '1'; } catch (e) { /* storage unavailable */ }
  const apply = () => {
    document.documentElement.dataset.pmGrid = open ? '1' : '0';
    document.querySelectorAll('[data-pm-toggle]').forEach(b => b.setAttribute('aria-expanded', String(open)));
  };
  apply();
  document.addEventListener('click', e => {
    if (!e.target.closest('[data-pm-toggle]')) return;
    open = !open;
    try { localStorage.setItem('pmGrid', open ? '1' : '0'); } catch (err) { /* storage unavailable */ }
    apply();
  });
  document.addEventListener('htmx:afterSettle', apply);
})();

/* Search only on expansion. Keep goals local to each pool and A/B panel.
 * After a full swap the recipe selects reflect the actual assignment again. */
(function () {
  const saved = new Map();
  function remember(details) {
    const form = details.querySelector('form');
    const inputs = Array.from(form.elements).filter(el => el.name &&
      (el.name === 'objective' || el.name === 'target' || el.name.startsWith('users_')));
    saved.set(details.id, {open: details.open, values: inputs.map(el => [el.name, el.value])});
  }
  document.addEventListener('toggle', e => {
    const details = e.target;
    if (!details.matches?.('[data-deployments]') || !details.isConnected) return;
    remember(details);
    if (details.open) htmx.trigger(details.querySelector('form'), 'compare');
  }, true);
  document.addEventListener('change', e => {
    const details = e.target.closest('[data-deployments]');
    if (details) remember(details);
  });
  document.addEventListener('htmx:load', e => {
    e.detail.elt.querySelectorAll('[data-deployments]').forEach(details => {
      const prior = saved.get(details.id);
      if (!prior) return;
      const form = details.querySelector('form');
      for (const [key, value] of prior.values) {
        const input = form.elements.namedItem(key);
        if (input) input.value = value;
      }
      details.open = prior.open;
    });
  });
})();

/* Actions that erase work ask for a second click on the same button. The first
 * click swaps the label for the question; clicking elsewhere, leaving with the
 * keyboard or Escape puts it back. Runs in the capture phase, before htmx. */
(function () {
  let armed = null;
  function disarm() {
    if (!armed) return;
    armed.button.textContent = armed.label;
    armed.button.classList.remove('armed');
    armed = null;
  }
  document.addEventListener('click', e => {
    const button = e.target.closest('[data-confirm]');
    if (!button || armed?.button === button) { disarm(); return; }
    disarm();
    e.preventDefault();
    e.stopImmediatePropagation();
    armed = {button, label: button.textContent};
    button.textContent = button.dataset.confirm;
    button.classList.add('armed');
  }, true);
  document.addEventListener('focusout', e => { if (armed?.button === e.target) disarm(); });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') disarm(); });
})();
