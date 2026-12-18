let chartRequestEpoch = 0;
let chartScenarioVersion = 0;
const chartModeCache = new Map();
let modeSwitchInFlight = false;
let pendingModeSwitch = null;

function modePanelVariant(mode) {
  const button = Array.from(document.querySelectorAll('#modeTabs [data-mode]'))
    .find(item => item.dataset.mode === mode);
  return button?.dataset.variant || 'default';
}

function getRenderedModeVariant() {
  const tabs = document.getElementById('modeTabs');
  return tabs?.dataset?.modeVariant || 'default';
}

function setRenderedModeVariant(variant) {
  const tabs = document.getElementById('modeTabs');
  if (tabs && variant) tabs.dataset.modeVariant = variant;
}

function setActiveModeTab(mode) {
  const tabs = document.getElementById('modeTabs');
  if (!tabs) return;
  tabs.querySelectorAll('button[data-mode]').forEach(btn => {
    const active = btn.dataset.mode === mode;
    btn.classList.toggle('on', active);
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
  });
}

function invalidateChartModeCache() {
  chartScenarioVersion++;
  chartModeCache.clear();
  pendingModeSwitch = null;
}

function chartRequestUrl(path) {
  const query = userView.targetOn ? '?user_target=' + encodeURIComponent(userView.target) : '';
  return withTabUrl(path + query);
}

function cacheChartPayload(data, version) {
  if (!data || !data.mode || version !== chartScenarioVersion) return;
  chartModeCache.set(data.mode, data);
  if (data.mode === 'userpareto') {
    chartModeCache.set('usercapacity', { ...data, mode: 'usercapacity' });
  } else if (data.mode === 'usercapacity') {
    chartModeCache.set('userpareto', { ...data, mode: 'userpareto' });
  }
}

function applyModeSlots(slots, panelVariant) {
  if (slots && typeof slots === 'object') {
    Object.entries(slots).forEach(([id, html]) => {
      const slot = document.getElementById(id);
      if (!slot) return;
      slot.innerHTML = html || '';
      hydrateHtmx(slot);
      bindLiveSliders(slot);
    });
  }
  if (panelVariant) setRenderedModeVariant(panelVariant);
}

function sendModeSwitch(req) {
  modeSwitchInFlight = true;
  const cached = req.scenarioVersion === chartScenarioVersion ? chartModeCache.get(req.mode) : null;
  if (cached && !req.renderedFromCache && req.requestEpoch === chartRequestEpoch) {
    renderChart(cached);
    req.renderedFromCache = true;
  }
  const needChart = !cached;
  const needSlots = modePanelVariant(req.mode) !== getRenderedModeVariant();
  const body = new URLSearchParams({
    mode: req.mode,
    need_chart: needChart ? '1' : '0',
    need_slots: needSlots ? '1' : '0',
  });
  fetch(chartRequestUrl('/mode'), {
    method: 'POST',
    headers: requestHeaders({
      'X-Mode-Switch': 'json',
      'Content-Type': 'application/x-www-form-urlencoded;charset=UTF-8',
    }),
    body,
  })
    .then(async r => {
      if (!r.ok) {
        let message = `Request failed (${r.status})`;
        try {
          const err = await r.json();
          if (err && err.error) message = err.error;
        } catch {}
        throw new Error(message);
      }
      return r.json();
    })
    .then(payload => {
      if (payload?.chart) {
        cacheChartPayload(payload.chart, req.scenarioVersion);
      }
      if (req.requestEpoch === chartRequestEpoch) {
        if (payload?.slots) {
          applyModeSlots(payload.slots, payload.panel_variant);
        } else if (payload?.panel_variant && !needSlots) {
          setRenderedModeVariant(payload.panel_variant);
        }
        if (payload?.chart && !req.renderedFromCache) {
          renderChart(payload.chart);
        }
      }
    })
    .catch(error => {
      if (req.requestEpoch === chartRequestEpoch) {
        console.error(error);
        if (req.previousMode && !req.renderedFromCache) {
          setActiveModeTab(req.previousMode);
        }
        showToast(error.message || 'Could not switch view.');
      }
    })
    .finally(() => {
      modeSwitchInFlight = false;
      const next = pendingModeSwitch;
      pendingModeSwitch = null;
      if (next) sendModeSwitch(next);
    });
}

function switchChartMode(mode) {
  if (!mode) return;
  const tabs = document.getElementById('modeTabs');
  const activeBtn = tabs?.querySelector('button[data-mode].on');
  const previousMode = activeBtn?.dataset?.mode || lastChartData?.mode || '';
  const cached = chartModeCache.get(mode);
  if (
    previousMode === mode &&
    lastChartData?.mode === mode &&
    modePanelVariant(mode) === getRenderedModeVariant() &&
    !modeSwitchInFlight
  ) {
    return;
  }
  const requestEpoch = ++chartRequestEpoch;
  const scenarioVersion = chartScenarioVersion;
  setActiveModeTab(mode);
  let renderedFromCache = false;
  if (cached) {
    renderChart(cached);
    renderedFromCache = true;
  }
  const req = { mode, previousMode, requestEpoch, scenarioVersion, renderedFromCache };
  if (modeSwitchInFlight) {
    pendingModeSwitch = req;
  } else {
    sendModeSwitch(req);
  }
}

document.addEventListener('click', event => {
  const btn = event.target?.closest?.('#modeTabs button[data-mode]');
  if (!btn) return;
  switchChartMode(btn.dataset.mode);
});

document.addEventListener('htmx:beforeRequest', event => {
  if (event?.detail?.requestConfig?.verb?.toLowerCase() !== 'get') {
    chartRequestEpoch++;
    invalidateChartModeCache();
  }
});
function refreshChart() {
  const requestEpoch = ++chartRequestEpoch;
  const scenarioVersion = chartScenarioVersion;
  if (!document.getElementById('mc')) return;
  fetch(chartRequestUrl('/api/chart-data'), { headers: requestHeaders() })
    .then(r => { if (!r.ok) throw new Error(`Chart request failed (${r.status})`); return r.json(); })
    .then(data => {
      cacheChartPayload(data, scenarioVersion);
      if (requestEpoch === chartRequestEpoch) renderChart(data);
    })
    .catch(error => { if (requestEpoch === chartRequestEpoch) console.error(error); });
}
