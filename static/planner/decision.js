/* Decision models: mean response time against arrival rate. Each model is a
 * band spanning a range of input lengths, with a solid line at one reference
 * length. The server sends, per model and length, capacity (decisions/s) and
 * the time one request takes alone; the curve comes from a queue model:
 * M/D/c, with c = capacity × single-request time (1 when batching adds no
 * throughput), Erlang-C wait halved for deterministic service. */
const decisionView = { off: new Set(), lo: null, hi: null, ref: null, target: null };
try { decisionView.target = Number(localStorage.getItem('decisionTargetMs')) || null; } catch (e) { /* storage unavailable */ }

function showDecisionExtras(show) {
  ['chartControls', 'chartReadout'].forEach(id => {
    const node = document.getElementById(id);
    if (!node) return;
    node.hidden = !show;
    if (!show) node.replaceChildren();
  });
}

function decisionResponseMs(mu, serviceMs, lam) {
  if (!(mu > 0) || !(serviceMs > 0) || lam >= mu) return null;
  const s = serviceMs / 1000;
  const c = Math.max(1, Math.round(mu * s));
  const mu1 = mu / c;
  const a = lam / mu1;
  let sum = 0, term = 1;
  for (let k = 0; k < c; k++) { sum += term; term *= a / (k + 1); }
  const top = term * c / (c - a);
  const wait = (top / (sum + top)) / (c * mu1 - lam) / 2;
  return (s + wait) * 1000;
}

function decisionLenLabel(len) {
  return len >= 1024 && len % 1024 === 0 ? `${len / 1024}k` : String(len);
}

function renderDecisionChart(data, el, theme) {
  const css = getComputedStyle(document.documentElement);
  const red = css.getPropertyValue('--red').trim() || '#b42e2e';
  const mono = css.getPropertyValue('--mono').trim() || 'monospace';
  const fmt = v => v >= 100 ? Math.round(v).toLocaleString() : v >= 10 ? v.toFixed(1) : v.toFixed(2);
  const YCAP = 1500;
  const useCases = Array.isArray(data.use_cases) ? data.use_cases : [];
  const models = (data.datasets || []).map(ds => ({
    ...ds,
    byLen: new Map((ds.data || []).filter(p => p.y != null && p.service_ms != null).map(p => [Number(p.x), p])),
  }));
  const lengths = [...new Set((data.datasets || []).flatMap(ds => (ds.data || []).map(p => Number(p.x))))].sort((a, b) => a - b);
  const view = decisionView;
  const ucLens = useCases.map(u => u.len);
  if (!lengths.includes(view.ref)) view.ref = ucLens[0] ?? (lengths.includes(512) ? 512 : lengths[0]);
  if (!lengths.includes(view.lo) || !lengths.includes(view.hi)) {
    const lo = ucLens.length ? Math.min(...ucLens) : 512;
    const hi = ucLens.length ? Math.max(...ucLens) : 512;
    view.lo = lengths.filter(l => l <= lo / 2).pop() ?? lengths[0];
    view.hi = lengths.find(l => l >= hi * 2) ?? lengths[lengths.length - 1];
  }

  const sample = (mu, serviceMs, xMin) => {
    const pts = [];
    const steps = 140;
    for (let i = 0; i <= steps; i++) {
      const lam = xMin * Math.pow(mu * 0.995 / xMin, i / steps);
      const t = decisionResponseMs(mu, serviceMs, lam);
      if (t == null || t > YCAP) break;
      pts.push([lam, t]);
    }
    pts.push([mu, YCAP]);
    return pts;
  };

  const visible = models.filter(m => !view.off.has(m.label));
  const peaks = useCases.map(u => u.peak_rps).filter(v => v > 0);
  const mus = visible.flatMap(m => [...m.byLen.values()].map(p => p.y));
  const floors = visible.flatMap(m => [...m.byLen.values()].map(p => p.service_ms));
  const xMin = Math.pow(10, Math.floor(Math.log10(Math.min(0.1, ...peaks.map(v => v / 3)))));
  const xMax = Math.pow(10, Math.ceil(Math.log10(Math.max(10, ...mus, ...peaks) * 1.5)));
  const yMin = Math.pow(10, Math.floor(Math.log10(Math.max(0.01, Math.min(1, ...floors) * 0.8))));

  const series = [];
  visible.forEach(m => {
    const color = m.borderColor || m.color;
    const lo = m.byLen.get(view.lo);
    const hiLen = [...m.byLen.keys()].filter(l => l <= view.hi && l >= view.lo).pop();
    const hi = hiLen != null ? m.byLen.get(hiLen) : null;
    if (lo && hi && hiLen !== view.lo) {
      const poly = sample(lo.y, lo.service_ms, xMin).concat(sample(hi.y, hi.service_ms, xMin).reverse());
      series.push({
        type: 'custom', name: `${m.label} band`, silent: true, z: 1, data: [0],
        renderItem: (params, api) => ({
          type: 'polygon',
          shape: { points: poly.map(pt => api.coord(pt)) },
          style: { fill: color, opacity: 0.1, stroke: color, lineWidth: 0.8 },
        }),
      });
    }
    const ref = m.byLen.get(view.ref);
    if (ref) {
      series.push({
        type: 'line', name: m.label, z: 3, showSymbol: false,
        data: sample(ref.y, ref.service_ms, xMin).map(pt => ({ value: pt, hardware: m.hardware || '' })),
        lineStyle: { color, width: 2.2 }, itemStyle: { color },
        endLabel: { show: true, distance: 4, formatter: `${fmt(ref.y)}/s`, color, fontFamily: mono, fontSize: 10 },
        emphasis: { disabled: true },
      });
    }
  });
  const marks = useCases.filter(u => u.peak_rps > 0).map(u => ({
    xAxis: u.peak_rps,
    label: {
      formatter: `${u.name} · ${decisionLenLabel(u.len)} tok · ${fmt(u.peak_rps)}/s${u.batch ? ' mean' : ' peak'}`,
      position: 'insideEndTop', color: theme.text, fontFamily: theme.fontFamily, fontSize: 10,
    },
    lineStyle: { color: theme.text, type: u.batch ? 'dashed' : 'solid', width: 1, opacity: 0.7 },
  }));
  if (view.target) {
    marks.push({
      yAxis: view.target,
      label: { formatter: `target ${fmt(view.target)} ms`, position: 'insideStartTop', color: red, fontFamily: mono, fontSize: 10 },
      lineStyle: { color: red, type: 'dashed', width: 1 },
    });
  }
  if (marks.length) series.push({ type: 'line', data: [], silent: true, markLine: { symbol: 'none', silent: true, data: marks } });

  chart.setOption({
    ...baseOption(theme, params => {
      // Values are computed at the pointer's arrival rate, not read off the
      // sampled curve, so they are exact for any x.
      const lam = Number(Array.isArray(params) ? params[0]?.axisValue : params?.value?.[0]);
      if (!(lam > 0)) return '';
      const cell = p => {
        if (!p) return '<span style="color:' + theme.tc + ';">—</span>';
        const t = decisionResponseMs(p.y, p.service_ms, lam);
        return t == null ? `<b style="color:${red};">over capacity</b>` : `<b>${fmt(t)} ms</b>`;
      };
      const near = useCases.filter(u => u.peak_rps > 0 && Math.abs(Math.log10(u.peak_rps / lam)) < 0.04);
      let html = axisHeader(theme, 'Arriving', `${fmt(lam)} decisions/s`);
      if (near.length) {
        html += near.map(u => `<div style="color:${theme.tc};font-size:10px;margin:-2px 0 5px;">${escapeTooltipHtml(u.name)} · ${u.batch ? 'mean' : 'peak'}</div>`).join('');
      }
      html += `<table style="border-collapse:collapse;font-size:11px;font-family:${theme.fontFamily};">` +
        `<tr style="color:${theme.tc};font-size:10px;"><td></td>` +
        `<td style="padding:0 0 3px 10px;text-align:right;">${decisionLenLabel(view.ref)} tok</td>` +
        `<td style="padding:0 0 3px 10px;text-align:right;">busy</td>` +
        `<td style="padding:0 0 3px 10px;text-align:right;">${decisionLenLabel(view.lo)} tok</td>` +
        `<td style="padding:0 0 3px 10px;text-align:right;">${decisionLenLabel(view.hi)} tok</td></tr>`;
      visible.forEach(m => {
        const ref = m.byLen.get(view.ref);
        const busy = ref ? Math.min(lam / ref.y, 1) : null;
        html += `<tr><td style="white-space:nowrap;padding:1px 0;"><span style="display:inline-block;width:10px;height:2.5px;background:${m.borderColor || m.color};margin-right:6px;vertical-align:middle;"></span>${escapeTooltipHtml(m.short_label || m.label)}</td>` +
          `<td style="padding:1px 0 1px 10px;text-align:right;white-space:nowrap;">${cell(ref)}</td>` +
          `<td style="padding:1px 0 1px 10px;text-align:right;color:${theme.tc};">${busy == null ? '—' : Math.round(busy * 100) + '%'}</td>` +
          `<td style="padding:1px 0 1px 10px;text-align:right;white-space:nowrap;">${cell(m.byLen.get(view.lo))}</td>` +
          `<td style="padding:1px 0 1px 10px;text-align:right;white-space:nowrap;">${cell(m.byLen.get(view.hi))}</td></tr>`;
      });
      return html + '</table>' +
        `<div style="color:${theme.tc};font-size:9.5px;margin-top:5px;">mean response time · busy = share of capacity at the reference length</div>`;
    }, 'axis'),
    grid: { top: 30, right: 64, bottom: 48, left: 22, containLabel: true },
    xAxis: axisCommon(theme, 'Decisions per second arriving', fmt, { type: 'log', min: xMin, max: xMax, nameGap: 30 }),
    yAxis: axisCommon(theme, 'Mean response time, ms', fmt, {
      type: 'log', min: yMin, max: 2000,
      nameLocation: 'end', nameGap: 10,
      nameTextStyle: { color: theme.tc, fontFamily: theme.fontFamily, fontSize: 11.5, align: 'left' },
    }),
    series,
  });

  renderDecisionControls(models, lengths, useCases, data);
  renderDecisionReadout(visible, useCases, fmt);
  setChartCaption(models.length
    ? 'The band and reference line assume one question with four options. Vertical lines show peak requests/s or the batch mean. The table uses each project’s questions and options. Response times are queue estimates.'
    : 'No decision model is deployed.');
}

function renderDecisionControls(models, lengths, useCases, data) {
  const root = document.getElementById('chartControls');
  if (!root) return;
  const view = decisionView;
  const opts = sel => lengths.map(l => {
    const uc = useCases.find(u => u.len === l);
    return `<option value="${l}"${l === sel ? ' selected' : ''}>${decisionLenLabel(l)}${uc ? ` · ${escapeTooltipHtml(uc.name)}` : ''}</option>`;
  }).join('');
  const pick = key => `<span class="pick"><span class="lbl">${decisionLenLabel(view[key])}</span><span class="car">▾</span><select data-dc="${key}" aria-label="${key === 'ref' ? 'Reference length' : key === 'lo' ? 'Shortest length' : 'Longest length'}">${opts(view[key])}</select></span>`;
  const chips = models.map(m => `<button type="button" class="dc-chip" data-dc-model="${escapeTooltipHtml(m.label)}" aria-pressed="${!view.off.has(m.label)}" title="${escapeTooltipHtml(m.hardware || '')}"><i style="background:${m.borderColor || m.color}"></i>${escapeTooltipHtml(m.short_label || m.label)}</button>`).join('');
  root.innerHTML =
    `<span class="dc-chips">${chips}</span>` +
    `<label>Lengths ${pick('lo')} to ${pick('hi')} tok</label>` +
    `<label>Line at ${pick('ref')} tok</label>` +
    `<label>Target <input type="number" min="0" step="5" data-dc="target" value="${view.target || ''}" placeholder="none"> ms</label>`;
  root.hidden = false;
  root.onclick = e => {
    const chip = e.target.closest('[data-dc-model]');
    if (!chip) return;
    const label = chip.dataset.dcModel;
    if (view.off.has(label)) view.off.delete(label); else view.off.add(label);
    renderChart(data);
  };
  root.onchange = e => {
    const key = e.target.dataset?.dc;
    if (!key) return;
    const value = Number(e.target.value);
    if (key === 'target') {
      view.target = value > 0 ? value : null;
      try { localStorage.setItem('decisionTargetMs', view.target ? String(view.target) : ''); } catch (err) { /* storage unavailable */ }
    } else {
      view[key] = value;
      if (view.lo > view.hi) [view.lo, view.hi] = [view.hi, view.lo];
    }
    renderChart(data);
  };
}

function renderDecisionReadout(visible, useCases, fmt) {
  const root = document.getElementById('chartReadout');
  if (!root) return;
  if (!useCases.length || !visible.length) {
    root.innerHTML = visible.length ? '<p class="T">No decision use case in the workload. Add one in step 2 to see where its peak falls.</p>' : '';
    root.hidden = !root.innerHTML;
    return;
  }
  const target = decisionView.target;
  const head = '<tr><th>Model</th>' + useCases.map(u =>
    `<th colspan="3" class="as-written">${escapeTooltipHtml(u.name)} · ${decisionLenLabel(u.len)} tok · ${fmt(u.peak_rps)}/s ${u.batch ? 'mean' : 'peak'}</th>`).join('') + '</tr>' +
    '<tr><th></th>' + useCases.map(() => '<th>capacity</th><th>response</th><th>headroom</th>').join('') + '</tr>';
  const rows = visible.map(m => `<tr><td><i style="background:${m.borderColor || m.color}"></i>${escapeTooltipHtml(m.short_label || m.label)}</td>` +
    useCases.map((u, index) => {
      const p = m.case_points?.[index];
      if (!p?.y) return '<td class="dim" colspan="3">unsupported request or does not fit</td>';
      const t = decisionResponseMs(p.y, p.service_ms, u.peak_rps);
      const late = t != null && target && t > target && !u.batch;
      const response = t == null ? '<td class="bad">over capacity</td>' : `<td class="${late ? 'bad' : ''}">${fmt(t)} ms</td>`;
      const room = u.peak_rps > 0 ? p.y / u.peak_rps : null;
      return `<td>${fmt(p.y)}/s</td>${response}<td class="${room != null && room < 1.4 ? 'bad' : ''}">${room == null ? '—' : fmt(room) + '×'}</td>`;
    }).join('') + '</tr>').join('');
  root.innerHTML = `<table class="dc-read"><thead>${head}</thead><tbody>${rows}</tbody></table>`;
  root.hidden = false;
}
