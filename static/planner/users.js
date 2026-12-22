/* Per-user speed (User Pareto) and per-model capacity strips (User
 * Capacity). Both read the same series. User Pareto has two view toggles,
 * remembered per browser: end labels on the chart or as a table below, and
 * an optional per-user speed target. */
const userView = { labels: 'chart', targetOn: false, target: 50 };
try {
  userView.labels = localStorage.getItem('userChartLabels') === 'table' ? 'table' : 'chart';
  userView.targetOn = localStorage.getItem('userChartTargetOn') === '1';
  const saved = Number(localStorage.getItem('userChartTarget'));
  if (Number.isFinite(saved) && saved >= 1) userView.target = saved;
} catch (e) { /* storage unavailable */ }
// Label columns and the compact legend must be laid out again on resize.
let chartRerenderOnResize = false;

function saveUserView() {
  try {
    localStorage.setItem('userChartLabels', userView.labels);
    localStorage.setItem('userChartTargetOn', userView.targetOn ? '1' : '');
    localStorage.setItem('userChartTarget', String(userView.target));
  } catch (e) { /* storage unavailable */ }
}

function userTooltipRow(p, theme, fmtUserTok) {
  const raw = p.data?.raw;
  const yStr = raw?.y != null ? `${fmtUserTok(Number(raw.y))} tok/s/user` : 'OOM';
  const detail = raw?.y != null ? ` <span style="color:${theme.tc};font-size:10px;">total ${Number(raw.total_tps).toLocaleString()} tok/s · ${Number(raw.lat).toFixed(1)}ms/tok</span>` : '';
  const oom = raw?.y == null;
  return `<div style="display:flex;flex-wrap:wrap;align-items:center;gap:7px;padding:2px 0;font-family:${theme.fontFamily};font-size:11px;">` +
    `<span style="display:inline-block;width:10px;height:2.5px;border-radius:2px;background:${p.data?.lineColor || p.color};flex-shrink:0;"></span>` +
    `<span style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:140px;color:${theme.text};">${escapeTooltipHtml(p.seriesName)}</span>` +
    `<span style="margin-left:4px;text-align:right;font-weight:600;color:${oom ? 'var(--red)' : theme.text};">${yStr}${detail}</span>` +
    `</div>` + hardwareDisclosureHtml(p, theme) + specDisclosureHtml(p, theme);
}

function userAxisTooltip(theme, fmtUserTok) {
  return paramsArr => {
    if (!Array.isArray(paramsArr) || !paramsArr.length) return '';
    const rows = paramsArr.filter(p => p.data?.raw);
    if (!rows.length) return '';
    const xVal = Number(rows[0].axisValue ?? rows[0].data?.value?.[0]);
    let html = axisHeader(theme, 'Concurrent users', xVal.toLocaleString());
    [...rows]
      .sort((a, b) => (b.data?.raw?.y ?? -Infinity) - (a.data?.raw?.y ?? -Infinity))
      .forEach(p => { html += userTooltipRow(p, theme, fmtUserTok); });
    return html;
  };
}

function userPoints(ds) { return (ds.data || []).filter(p => p.y != null); }

// The runtime can run out of stream slots before its KV pool fills.
function userEnd(ds, xMax) {
  const pts = userPoints(ds);
  if (!pts.length) return null;
  const last = pts[pts.length - 1];
  const x = Number(last.x);
  const limit = x === ds.stream_limit ? 'stream limit'
    : xMax && x < Number(xMax) ? (ds.sustained ? 'batch or cache limit' : 'KV cache full') : null;
  return { x, y: Number(last.y), raw: last, limit };
}

// A bar marks the deployment's concurrency limit.
function userSeries(ds, xMax, opts = {}) {
  const s = makeSeries(ds, true);
  const end = userEnd(ds, xMax);
  if (end?.limit) {
    s.data = s.data.map(d => d.raw === end.raw
      ? { ...d, symbol: 'rect', symbolSize: [3, 14], itemStyle: { color: ds.borderColor, borderWidth: 0 } }
      : d);
  }
  if (opts.solid) s.lineStyle = { ...s.lineStyle, type: 'solid' };
  if (opts.grid != null) { s.xAxisIndex = opts.grid; s.yAxisIndex = opts.grid; }
  return s;
}

// Log-2 y range cropped to the data, so no band of the plot sits empty.
function userYRange(datasets) {
  const ys = datasets.flatMap(ds => userPoints(ds).map(p => Number(p.y))).filter(v => v > 0);
  if (!ys.length) return {};
  return { min: 2 ** Math.floor(Math.log2(Math.min(...ys))), max: 2 ** Math.ceil(Math.log2(Math.max(...ys))) };
}

function userEndText(ds, end, fmtBatch, fmtUserTok) {
  return end.limit
    ? `full load: ${fmtBatch(end.x)} users × ${fmtUserTok(end.y)} tok/s`
    : `${fmtBatch(end.x)} users: ${fmtUserTok(end.y)} tok/s`;
}

// End labels stacked in a column right of the grid, joined to their line
// ends by dotted leaders, so they never overlap each other or the lines.
function userLabelColumn(theme, datasets, xMax, gridIndex, f) {
  const rect = chart.getModel().getComponent('grid', gridIndex).coordinateSystem.getRect();
  const colX = rect.x + rect.width + 22;
  const gap = 31;
  const items = datasets.map(ds => {
    const end = userEnd(ds, xMax);
    if (!end) return null;
    const [px, py] = chart.convertToPixel({ gridIndex }, [end.x, end.y]);
    return { ds, end, px, py, ly: py };
  }).filter(Boolean).sort((a, b) => a.py - b.py);
  if (!items.length) return [];
  for (let i = 1; i < items.length; i++) items[i].ly = Math.max(items[i].ly, items[i - 1].ly + gap);
  const over = items[items.length - 1].ly - (rect.y + rect.height);
  if (over > 0) items.forEach(it => { it.ly -= over; });
  for (let i = items.length - 2; i >= 0; i--) items[i].ly = Math.min(items[i].ly, items[i + 1].ly - gap);
  return items.flatMap(({ ds, end, px, py, ly }) => [
    {
      type: 'polyline', silent: true, z: 1,
      shape: { points: [[px + 5, py], [colX - 14, py], [colX - 4, ly]] },
      style: { stroke: ds.borderColor, lineWidth: 1, lineDash: [2, 3], fill: 'none', opacity: 0.6 },
    },
    {
      type: 'text', silent: true, x: colX, y: ly - 14,
      style: {
        text: `{n|${echarts.format.truncateText(ds.short_label || ds.label, 208, '600 11.5px ' + theme.fontFamily, '…')}}\n{s|${userEndText(ds, end, f.fmtBatch, f.fmtUserTok)}}`,
        rich: {
          n: { fill: ds.borderColor, fontFamily: theme.fontFamily, fontSize: 11.5, fontWeight: 600, lineHeight: 15 },
          s: { fill: theme.tc, fontFamily: theme.fontFamily, fontSize: 10.5, lineHeight: 13 },
        },
      },
    },
  ]);
}

// The server includes the last passing integer and its neighbour. Read the
// actual evaluated point, including its speed and aggregate throughput.
function userAtTarget(ds, target, xMax) {
  const end = userEnd(ds, xMax);
  const hit = userPoints(ds).reverse().find(p => p.y >= target);
  if (!hit) return { users: 0, limit: 'too slow with one user' };
  return {
    users: hit.x, y: hit.y, total: hit.total_tps,
    limit: hit === end.raw ? end.limit || 'end of axis' : 'speed',
  };
}

function refreshUserTarget() {
  saveUserView();
  invalidateChartModeCache();
  refreshChart();
}

function renderUserControls(data) {
  const root = document.getElementById('chartControls');
  if (!root) return;
  const seg = (value, label) =>
    `<button type="button" data-uv-labels="${value}" aria-pressed="${userView.labels === value}">${label}</button>`;
  root.innerHTML =
    `<label>Labels <span class="seg-ctl" role="group" aria-label="Chart labels">${seg('chart', 'On chart')}${seg('table', 'Table')}</span></label>` +
    `<label><button type="button" class="dc-chip uv" data-uv-target-on aria-pressed="${userView.targetOn}">Speed target</button>` +
    (userView.targetOn ? ` <span class="u-input"><input type="number" min="1" step="5" data-uv-target value="${userView.target}" aria-label="Target tok/s per user"><span class="u-affix r">tok/s</span></span>` : '') +
    `</label>`;
  root.hidden = false;
  root.onclick = e => {
    const labels = e.target.closest('[data-uv-labels]');
    if (labels) userView.labels = labels.dataset.uvLabels;
    else if (e.target.closest('[data-uv-target-on]')) {
      userView.targetOn = !userView.targetOn;
      return refreshUserTarget();
    }
    else return;
    saveUserView();
    renderChart(data);
  };
  root.onchange = e => {
    if (!e.target.matches('[data-uv-target]')) return;
    const v = Number(e.target.value);
    if (!Number.isFinite(v) || v < 1) {
      e.target.value = userView.target;
      return;
    }
    userView.target = v;
    refreshUserTarget();
  };
}

function renderUserReadout(html) {
  const root = document.getElementById('chartReadout');
  if (!root) return;
  root.innerHTML = html;
  root.hidden = !html;
}

function bindUserReadoutHover(datasets) {
  const root = document.getElementById('chartReadout');
  root?.querySelectorAll('tr[data-ux]').forEach(tr => {
    const name = datasets[Number(tr.dataset.ux)]?.label;
    const on = () => chart?.dispatchAction({ type: 'highlight', seriesName: name });
    const off = () => chart?.dispatchAction({ type: 'downplay', seriesName: name });
    tr.addEventListener('mouseenter', on);
    tr.addEventListener('mouseleave', off);
  });
}

// Keep A/B colors paired for identical deployments. Distinguish layouts
// even when all copies of a checkpoint have the same draft setting.
function userDraftSeries(datasets, theme) {
  const colors = theme.dk ? ['#6fb3ff', '#58ceae', '#f9b85c', '#ce98ff'] : ['#245db9', '#087967', '#995700', '#8547ab'];
  const used = new Set(datasets.map(ds => ds.borderColor.toLowerCase()));
  const alternatives = new Map();
  const drafts = datasets.some(ds => ds.draft_label);
  return datasets.map(ds => {
    const mode = ds.draft_label || 'Off';
    const name = ds.short_label || ds.label;
    const peers = datasets.filter(other => other.borderColor === ds.borderColor);
    const layouts = peers.some(other => other.layout !== ds.layout || other.hardware !== ds.hardware);
    const key = JSON.stringify([ds.borderColor, mode, ds.layout, ds.hardware]);
    if (!alternatives.has(key)) {
      const first = peers[0];
      const color = first === ds ? ds.borderColor :
        colors.find(c => !used.has(c)) || colors[alternatives.size % colors.length];
      alternatives.set(key, color);
      used.add(color.toLowerCase());
    }
    const short_label = [layouts && ds.layout, drafts && mode, name].filter(Boolean).join(' · ');
    return { ...ds, short_label, borderColor: alternatives.get(key) };
  });
}

function comparisonHeader(ds) {
  const n = ds?.comparison?.users;
  return n ? `<th>Total tok/s at ${n.toLocaleString()} ${n === 1 ? 'user' : 'users'}</th><th>Sensitivity range</th>` : '';
}

function comparisonCells(ds) {
  const c = ds.comparison;
  return c ? `<td>${c.total.toLocaleString()}</td><td>${c.low.toLocaleString()}–${c.high.toLocaleString()}</td>` : '';
}

function userDraftCaption(datasets) {
  const auto = datasets.some(ds => ds.spec_auto)
    ? ' Auto chooses a depth or Off at each sampled load. Hover to see which.'
    : '';
  const notes = [...new Set(datasets.map(ds => ds.acceptance_note).filter(Boolean))];
  return auto + notes.map(note => ' ' + note).join('');
}

function renderUserChart(data, el, theme, datasets, f) {
  datasets = userDraftSeries(datasets, theme);
  if (data.mode === 'usercapacity') {
    chartRerenderOnResize = true;
    renderUserCapacityChart(data, theme, datasets, f);
    return;
  }
  const { fmtBatch, narrowChart } = f;
  const xMax = data.x_max;
  const { labels, target } = userView;
  const targetOn = userView.targetOn && data.user_target === target;
  // Keep the last passing rate distinguishable from its failing neighbour.
  const fmtUserTok = v => {
    if (!targetOn) return f.fmtUserTok(v);
    if (v === target) return v.toLocaleString(undefined, { minimumFractionDigits: 1, maximumFractionDigits: 6 });
    return Math.abs(v - target) < 0.1 ? v.toFixed(3) : f.fmtUserTok(v);
  };
  const sideLabels = labels === 'chart' && !narrowChart;
  renderUserControls(data);
  renderUserReadout('');
  chartRerenderOnResize = labels === 'chart';

  const axisFmt = v => Math.round(Number(v)).toLocaleString();
  const yRange = userYRange(datasets);
  const yMin = Math.min(yRange.min ?? Infinity, targetOn ? 2 ** Math.floor(Math.log2(target)) : Infinity);
  const yMax = Math.max(yRange.max ?? 0, targetOn ? 2 ** Math.ceil(Math.log2(target)) : 0);
  const hits = targetOn ? datasets.map((ds, i) => ({ ds, i, ...userAtTarget(ds, target, xMax) })) : [];
  // On a narrow log axis the final quarter can be just one label wide.
  const labelAtStart = narrowChart && hits.some(h => h.users > xMax ** 0.75)
    && !hits.some(h => h.users >= 1 && h.users < xMax ** 0.25);

  const targetSeries = targetOn ? [
    {
      type: 'line', data: [], silent: true, tooltip: { show: false },
      markArea: {
        silent: true,
        itemStyle: { color: theme.dk ? 'rgba(255,255,255,.04)' : 'rgba(0,0,0,.04)' },
        label: { show: true, position: 'insideBottomLeft', color: theme.tc, fontFamily: theme.fontFamily, fontSize: 10.5, formatter: 'slower than target' },
        data: [[{ yAxis: yMin }, { yAxis: target }]],
      },
      markLine: {
        silent: true, symbol: 'none',
        lineStyle: { color: theme.tc, type: 'solid', width: 1 },
        label: { position: labelAtStart ? 'insideStartTop' : 'insideEndTop', color: theme.text, fontFamily: theme.fontFamily, fontSize: 11, fontWeight: 600, formatter: `${fmtUserTok(target)} tok/s` },
        data: [{ yAxis: target }],
      },
    },
    {
      type: 'scatter', z: 5, symbolSize: 9, silent: true, tooltip: { show: false },
      labelLayout: { hideOverlap: true },
      data: hits.filter(h => h.users >= 1).map(h => ({
        value: [h.users, h.y],
        itemStyle: { color: h.ds.borderColor, borderColor: theme.bg, borderWidth: 2 },
        label: { show: true, position: hits.some(other => other.users > 0 && other.users < h.users) ? 'top' : 'bottom', distance: 4, color: h.ds.borderColor, fontFamily: theme.fontFamily, fontSize: 10.5, fontWeight: 600, formatter: h.users.toLocaleString() },
      })),
    },
  ] : [];

  chart.setOption({
    ...baseOption(theme, userAxisTooltip(theme, fmtUserTok), 'axis'),
    // Labels: a column right of the plot, a table below it, or (narrow
    // screens, where the column would squeeze the plot) a legend.
    grid: { top: narrowChart ? 58 : 34, right: sideLabels ? 236 : 18, bottom: 48, left: 22, containLabel: true },
    legend: narrowChart && labels === 'chart' ? {
      show: true, type: 'scroll', top: 0, left: 8, right: 8, icon: 'roundRect', itemWidth: 14, itemHeight: 5,
      textStyle: { color: theme.tc, fontFamily: theme.fontFamily, fontSize: 11 },
      formatter: name => (datasets.find(d => d.label === name)?.short_label) || name,
    } : { show: false },
    xAxis: axisCommon(theme, 'Concurrent users', v => fmtBatch(Number(v)), {
      type: 'log', min: 1, max: xMax, nameGap: 30,
    }),
    yAxis: axisCommon(theme, targetOn ? 'Sustained output tok/s per user' : 'Decode tok/s each user sees', axisFmt, {
      type: 'log', logBase: 2,
      min: Number.isFinite(yMin) ? yMin : undefined,
      max: yMax > 0 ? yMax : undefined,
      nameLocation: 'end',
      nameGap: 12,
      nameTextStyle: { color: theme.tc, fontFamily: theme.fontFamily, fontSize: 11.5, align: 'left' },
    }),
    series: [...datasets.map(ds => userSeries(ds, xMax)), ...targetSeries],
  });
  if (sideLabels) chart.setOption({ graphic: userLabelColumn(theme, datasets, xMax, 0, f) });
  setChartCaption((targetOn
    ? 'Speed target includes prompt processing and generation over repeated requests. Bars mark batch, cache or stream limits.'
    : 'Decode speed excludes prompt processing. Turn on Speed target to include it. Bars mark cache or stream limits.') + userDraftCaption(datasets));

  const shared = comparisonHeader(datasets[0]);
  const note = shared ? '<div class="T">Same load across deployments. Range varies memory, compute and link efficiency by ±10% and expert reuse by ±5 percentage points. These are uncalibrated estimates.</div>' : '';
  if (labels === 'table') {
    const byIndex = new Map(hits.map(h => [h.i, h]));
    const order = datasets.map((ds, i) => ({ ds, i, end: userEnd(ds, xMax) })).filter(r => r.end)
      .sort((a, b) => b.end.x - a.end.x);
    const targetHead = targetOn ? `<th>Users at ≥ ${fmtUserTok(target)} tok/s</th><th>Limited by</th>` : '';
    const rows = order.map(({ ds, i, end }) => {
      const alone = userPoints(ds)[0];
      const h = byIndex.get(i);
      const targetCells = h ? `<td>${h.users.toLocaleString()}</td><td>${userLimitText(h, target, fmtUserTok)}</td>` : '';
      return `<tr data-ux="${i}"><td><i style="background:${ds.borderColor}"></i>${escapeTooltipHtml(ds.short_label || ds.label)}</td>` +
        `<td>${escapeTooltipHtml(ds.hardware || '')}</td>` +
        `<td>${fmtUserTok(Number(alone.y))}</td>` +
        `${comparisonCells(ds)}<td>${fmtBatch(end.x)}</td><td>${fmtUserTok(end.y)}</td>` +
        `<td>${Number(end.raw.total_tps).toLocaleString()}</td>` +
        `<td>${end.limit || 'end of axis'}</td>${targetCells}</tr>`;
    }).join('');
    renderUserReadout(`<table class="dc-read"><thead><tr><th>Model</th><th>Hardware</th><th>Alone tok/s</th>${shared}<th>Most users</th><th>tok/s each there</th><th>Total tok/s there</th><th>Stops because</th>${targetHead}</tr></thead><tbody>${rows}</tbody></table>${note}`);
    bindUserReadoutHover(datasets);
  } else if (targetOn) {
    const rows = [...hits].sort((a, b) => b.users - a.users).map(h =>
      `<tr data-ux="${h.i}"><td><i style="background:${h.ds.borderColor}"></i>${escapeTooltipHtml(h.ds.short_label || h.ds.label)}</td>` +
      `${comparisonCells(h.ds)}<td>${h.users.toLocaleString()}</td>` +
      `<td>${h.users >= 1 ? fmtUserTok(h.y) : '—'}</td>` +
      `<td>${h.users >= 1 ? h.total.toLocaleString() : '—'}</td>` +
      `<td>${userLimitText(h, target, fmtUserTok)}</td></tr>`).join('');
    renderUserReadout(`<table class="dc-read"><thead><tr><th>Model</th>${shared}<th>Users at ≥ ${fmtUserTok(target)} tok/s</th><th>tok/s each</th><th>Total tok/s</th><th>Limited by</th></tr></thead><tbody>${rows}</tbody></table>${note}`);
    bindUserReadoutHover(datasets);
  } else if (shared) {
    const rows = datasets.map((ds, i) =>
      `<tr data-ux="${i}"><td><i style="background:${ds.borderColor}"></i>${escapeTooltipHtml(ds.short_label || ds.label)}</td><td>${escapeTooltipHtml(ds.hardware || '')}</td>${comparisonCells(ds)}<td>${Number(userPoints(ds).at(-1).total_tps).toLocaleString()}</td></tr>`).join('');
    renderUserReadout(`<table class="dc-read"><thead><tr><th>Model</th><th>Hardware</th>${shared}<th>Total tok/s at slot limit</th></tr></thead><tbody>${rows}</tbody></table>${note}`);
    bindUserReadoutHover(datasets);
  }
}

function userLimitText(h, target, fmtUserTok) {
  return h.limit === 'speed' ? `drops below ${fmtUserTok(target)} tok/s` : h.limit;
}

// One strip per model from 1 user to the most it holds; each segment's
// opacity shows the per-user speed over that stretch of load.
function renderUserCapacityChart(data, theme, datasets, f) {
  const { fmtBatch, fmtUserTok, narrowChart } = f;
  const xMax = data.x_max;
  const yRange = userYRange(datasets);
  const order = datasets.map(ds => ({ ds, end: userEnd(ds, xMax) })).filter(r => r.end)
    .sort((a, b) => b.end.x - a.end.x);
  const cats = order.map(({ ds }) => echarts.format.truncateText(
    ds.short_label || ds.label, narrowChart ? 104 : 320, '11px ' + theme.fontFamily, '…'
  ));
  const lo = Math.log(yRange.min || 1), hi = Math.log(yRange.max || 2);
  const alpha = y => 0.14 + 0.86 * Math.min(1, Math.max(0, (Math.log(y) - lo) / (hi - lo || 1)));
  const segData = (ds, c) => {
    const pts = userPoints(ds);
    return pts.map((p, k) => ({
      value: [k ? Number(pts[k - 1].x) : Number(p.x), Number(p.x), c, Number(p.y)],
      raw: p, hardware: ds.hardware || '', draftLabel: ds.draft_label, lineColor: ds.borderColor,
      itemStyle: { color: echarts.color.modifyAlpha(ds.borderColor, alpha(Number(p.y))) },
    })).filter(d => d.value[1] > d.value[0]);
  };
  chart.setOption({
    ...baseOption(theme, p => p.data?.raw
      ? axisHeader(theme, 'Concurrent users', fmtBatch(Number(p.data.raw.x))) + userTooltipRow(p, theme, fmtUserTok)
      : '', 'item'),
    grid: { top: 18, right: narrowChart ? 18 : 190, bottom: 48, left: 22, containLabel: true },
    xAxis: axisCommon(theme, 'Concurrent users', v => fmtBatch(Number(v)), {
      type: 'log', min: 1, max: xMax, nameGap: 30,
    }),
    yAxis: {
      type: 'category', data: cats, inverse: true,
      axisLine: { show: false }, axisTick: { show: false }, splitLine: { show: false },
      axisLabel: { color: theme.text, fontFamily: theme.fontFamily, fontSize: 11 },
    },
    series: [
      ...order.map(({ ds }, c) => ({
        name: ds.label, type: 'custom',
        renderItem: (params, api) => {
          const a = api.coord([api.value(0), api.value(2)]);
          const b = api.coord([api.value(1), api.value(2)]);
          const h = Math.min(22, api.size([0, 1])[1] * 0.6);
          return { type: 'rect', shape: { x: a[0], y: a[1] - h / 2, width: Math.max(1, b[0] - a[0] + 0.5), height: h }, style: { fill: api.visual('color') } };
        },
        encode: { x: [0, 1], y: 2 },
        data: segData(ds, c),
      })),
      {
        type: 'scatter', silent: true, tooltip: { show: false }, z: 4,
        data: order.flatMap(({ ds, end }, c) => {
          const first = userPoints(ds)[0];
          return [
            {
              value: [end.x, c], symbol: end.limit ? 'rect' : 'none', symbolSize: [3, 26],
              itemStyle: { color: theme.text },
              label: {
                show: !narrowChart, position: 'right', distance: 8,
                formatter: `{b|${fmtBatch(end.x)} users} × ${fmtUserTok(end.y)} tok/s`,
                color: theme.tc, fontFamily: theme.fontFamily, fontSize: 10.5,
                rich: { b: { color: theme.text, fontWeight: 600, fontFamily: theme.fontFamily, fontSize: 10.5 } },
              },
            },
            {
              value: [Number(first.x), c], symbol: 'circle', symbolSize: 0,
              label: { show: true, position: 'right', distance: 4, formatter: `${fmtUserTok(Number(first.y))} alone`, color: theme.text, fontFamily: theme.fontFamily, fontSize: 10, fontWeight: 600 },
            },
          ];
        }),
      },
    ],
  });
  setChartCaption((data.user_target != null ? 'Sustained output includes prompt processing and generation.' : 'Decode speed excludes prompt processing.') + ' Darker means faster per user.' + userDraftCaption(datasets));
}
