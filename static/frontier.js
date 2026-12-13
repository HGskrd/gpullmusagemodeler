const byId = id => document.getElementById(id);
const picker = byId('picker');
const hardware = byId('hardware');
const floorInput = byId('floor');
const metric = byId('metric');
const plot = byId('plot');
const initial = new URLSearchParams(location.search);
let gpu = initial.get('gpu') || 'H100', count = Number(initial.get('count')) || 8;
let rows = [], chart, request, timer;
let metricKey = initial.get('metric') === 'aa' ? 'aa' : 'elo';
const pressed = el => el.getAttribute('aria-pressed') === 'true';
const press = (el, on) => el.setAttribute('aria-pressed', String(on));
const syncMetricButtons = () => {
  for (const b of metric.querySelectorAll('[data-metric]')) press(b, b.dataset.metric === metricKey);
};
syncMetricButtons();
for (const id of ['loss','estimates']) press(byId(id), initial.get(id) !== 'off');
let labelMode = initial.get('labels') === 'table' ? 'table' : 'chart';
if (initial.has('floor')) floorInput.value = initial.get('floor');
if (initial.has('gpu')) hardware.textContent = count + ' × ' + gpu;

function closePicker() {
  picker.hidden = true;
  hardware.setAttribute('aria-expanded', 'false');
}
function addGpuFromPicker(panel, key, button) {
  gpu = key;
  count = normalizedPickerGpuCount(button);
  hardware.textContent = count + ' × ' + button.dataset.gpuName;
  closePicker();
  hardware.focus();
  refresh();
}
hardware.onclick = async () => {
  if (!picker.hidden) return closePicker();
  picker.hidden = false;
  hardware.setAttribute('aria-expanded', 'true');
  if (!picker.querySelector('[data-gpu-picker]')) {
    picker.textContent = 'Loading hardware…';
    try {
      const response = await fetch('/picker/gpu');
      if (!response.ok) throw Error();
      picker.innerHTML = await response.text();
      picker.querySelector('.gpu-picker-hint').textContent = 'Choose a quantity, then select a variant';
      initGpuPicker(picker);
    } catch {
      picker.textContent = 'Could not load hardware. Reopen to retry.';
      return;
    }
  }
  picker.querySelector('input').focus();
};
document.addEventListener('click', event => {
  if (!event.target.closest('.hardware')) closePicker();
});

function displayMessage(message) {
  byId('status').textContent = '';
  byId('message').textContent = message;
  byId('message').hidden = false;
  plot.hidden = byId('legend').hidden = byId('labelTable').hidden = byId('rows').closest('.results').hidden = true;
}
async function refresh() {
  clearTimeout(timer);
  request?.abort();
  rows = [];
  if (!floorInput.checkValidity()) return displayMessage('Enter a speed of at least 0.01 tok/s per user.');
  request = new AbortController();
  const { signal } = request;
  displayMessage('Checking model capacity…');
  try {
    const params = new URLSearchParams({ gpu, count, floor:floorInput.value });
    const response = await fetch('/api/frontier?' + params, { signal });
    const data = await response.json();
    if (signal.aborted) return;
    if (!response.ok) return displayMessage(data.error || 'Could not calculate capacity.');
    updateLink();
    hardware.textContent = data.hardware;
    rows = data.rows;
    if (!rows.length) return displayMessage('No models meet this speed. Lower the minimum or choose more hardware.');
    render();
  } catch (error) {
    if (!signal.aborted) displayMessage('Could not load results. Change the speed or hardware to retry.');
  }
}

function updateLink() {
  const params = new URLSearchParams({gpu, count, floor:floorInput.value, metric:metricKey});
  for (const id of ['loss','estimates']) if (!pressed(byId(id))) params.set(id, 'off');
  if (labelMode === 'table') params.set('labels', 'table');
  history.replaceState(null, '', location.pathname + '?' + params);
}

function render() {
  const key = metricKey;
  const include = pressed(byId('estimates'));
  const adjust = pressed(byId('loss'));
  for (const b of byId('labels').children) press(b, b.dataset.labels === labelMode);
  const unit = key === 'elo' ? 'Elo' : 'AA';
  byId('scoreLabel').textContent = unit;
  byId('eloCalibration').hidden = key !== 'elo';
  byId('aaCalibration').hidden = key !== 'aa';
  if (!rows.length) return;
  const formats = [...byId('formats').querySelectorAll('[aria-pressed="true"]')].map(b => b.dataset.format);
  const visible = rows.filter(r => formats.includes(r.precision)).map(row => {
    const prediction = include ? row[key + '_estimate'] : null;
    const reference = row[key] ?? prediction?.score ?? null;
    const loss = row.loss[key];
    const adjusted = reference != null && adjust && loss > 0;
    const score = adjusted ? Number((reference-loss).toFixed(1)) : reference;
    return {...row, [key]:score, reference, prediction, adjusted, predicted:!!prediction};
  });
  if (!visible.length) return displayMessage('Select another weight format to see qualifying variants.');
  const rated = visible.filter(r => r[key] != null).sort((a,b) => b.users-a.users || b[key]-a[key]);
  const missing = visible.filter(r => r[key] == null);
  const best = [];
  for (const r of rated) {
    if (!best.length || r[key] > best.at(-1)[key]) best.push(r);
  }
  best.reverse();
  const modelCount = items => new Set(items.map(r => r.key)).size;
  const scored = modelCount(rated.filter(r => !r.predicted)) +
    (key === 'elo' ? ' published' : ' anchored') + ' · ' +
    modelCount(rated.filter(r => r.predicted)) + ' estimated';
  byId('status').textContent = modelCount(visible) + ' models · ' + scored + ' · ' + modelCount(missing) + ' unrated · ' + visible.length + ' variants';
  byId('legend').hidden = !rated.length;
  byId('message').hidden = true;
  plot.hidden = byId('rows').closest('.results').hidden = false;
  const body = byId('rows');
  body.replaceChildren();
  for (const r of [...rated.sort((a,b) => b[key]-a[key]), ...missing.sort((a,b) => b.users-a.users)]) {
    const row = body.insertRow();
    const source = r.prediction?.sources.join(' · ') || (key === 'elo' ? r.variant : r.aa != null ? 'Planner AA' : '');
    const score = r.predicted || r.adjusted ? '≈' + r[key] : r[key];
    for (const v of [r.name,r.precision.toUpperCase(),r.users,r.speed.toFixed(2),
      score,r.reference,r.loss[key],r.layout,r.artifact,r.loss.basis,source]) {
      row.insertCell().textContent = v == null || v === '' ? '—' : v;
    }
  }
  if (!chart) {
    chart = echarts.init(plot);
    // The label column is placed in pixels, so redraw rather than only resize.
    new ResizeObserver(() => { chart.resize(); render(); }).observe(plot);
  }
  const theme = chartTheme();
  const css = getComputedStyle(byId('formats'));
  const color = name => css.getPropertyValue('--' + name).trim();
  const max = Math.max(...visible.map(r => r.users));
  const log = max > 100;
  const x = users => log ? Math.log2(users) : users;
  const start = log ? Math.max(0, Math.floor(x(Math.min(...visible.map(r => r.users)))) - 1) : 1;
  // Spread coincident points by a few pixels, keeping the true counts in the tooltip.
  const groups = new Map();
  for (const r of visible) {
    const id = r.users + '/' + (r[key] ?? r.precision);
    if (!groups.has(id)) groups.set(id, []);
    groups.get(id).push(r);
  }
  const approx = r => r.predicted || r.adjusted;
  const label = r => (approx(r) ? '≈ ' : '') + r.name;
  const point = r => {
    const peers = groups.get(r.users + '/' + (r[key] ?? r.precision));
    const offset = (peers.indexOf(r) - (peers.length - 1) / 2) * Math.min(7, 32 / peers.length);
    return {
      name:label(r) + ' · ' + r.precision.toUpperCase(),
      value:[x(r.users),r[key] ?? formats.indexOf(r.precision)], row:r,
      symbol:r.predicted ? 'diamond' : 'circle',
      symbolOffset:[offset,0], itemStyle:{color:color(r.precision)}
    };
  };
  const stripHeight = formats.length * 18;
  const sideLabels = labelMode === 'chart' && plot.clientWidth >= 680 && best.length > 0;
  // Hold each score through the last user the corresponding model can serve.
  const line = best.flatMap((r,i) => [[i ? x(best[i-1].users) : start,r[key]],[x(r.users),r[key]]]);
  const userFmt = n => (log ? 2**n : n).toLocaleString();
  const xAxis = extra => {
    const axis = axisCommon(theme, '', userFmt, {
      type:'value', scale:false, min:start, max:log ? Math.ceil(x(max)+0.1) : Math.max(2,max+1),
      minInterval:1, interval:log ? 1 : undefined, ...extra
    });
    axis.axisLabel.hideOverlap = true;
    return axis;
  };
  const grid = {left:66, right:sideLabels ? 236 : 18};
  const scoreText = r => r[key] == null ? 'Unrated' : unit + ' ' + (approx(r) ? '≈' : '') + r[key];
  const tooltip = ({data}) => {
    const r = data.row, e = escapeTooltipHtml;
    const muted = `color:${theme.tc};font-size:10px;`;
    const lines = [
      r.users + ' users · ' + r.speed.toFixed(2) + ' tok/s each',
      scoreText(r) + (r.adjusted ? ' (' + r.reference + ' − ' + r.loss[key] + ')' : ''),
    ];
    const detail = [
      ...(adjust ? (r.loss[key] == null ? ['No loss estimate'] : r.loss.basis.split(' · ')) : ['Quantization adjustment off']),
      ...r.artifact.split(' · '), ...(r.prediction?.sources || [])
    ];
    return `<div style="font-size:9px;color:${theme.tc};text-transform:uppercase;letter-spacing:.04em;margin-bottom:6px;padding-bottom:5px;border-bottom:1px solid ${theme.border};">${e(r.precision.toUpperCase())} · ${e(r.layout)}</div>` +
      `<div style="font-weight:600;margin-bottom:2px;"><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${color(r.precision)};margin-right:7px;"></span>${e(label(r))}</div>` +
      lines.map(t => `<div style="margin-left:15px;">${e(t)}</div>`).join('') +
      `<div style="margin:4px 0 0 15px;${muted}">${detail.map(e).join('<br>')}</div>`;
  };
  const series = [
    {type:'line', data:line, symbol:'none', silent:true, z:1, lineStyle:{color:color('acc2'),width:2}},
    {type:'scatter', data:rated.filter(r => !best.includes(r)).map(point), symbolSize:7,
      itemStyle:{opacity:0.55}, emphasis:{itemStyle:{opacity:1}}},
    {type:'scatter', data:best.map(point), z:5, symbolSize:11,
      itemStyle:{borderColor:theme.bg,borderWidth:2,opacity:1}},
    {type:'scatter',xAxisIndex:1,yAxisIndex:1,data:missing.map(point),symbolSize:6,itemStyle:{opacity:0.7}}
  ];
  chart.setOption({
    ...baseOption(theme, tooltip, 'item'),
    animation:false,
    grid:[{...grid,top:34,bottom:stripHeight+80}, {...grid,height:stripHeight,bottom:53}],
    xAxis:[xAxis({axisLabel:{show:false},axisTick:{show:false}}),
      xAxis({gridIndex:1,name:'Concurrent users' + (log ? ' (log scale)' : ''),nameGap:30,splitLine:{show:false}})],
    yAxis:[axisCommon(theme, metric.querySelector('[data-metric][aria-pressed="true"]')?.textContent || (key === 'elo' ? 'Arena Text Elo' : 'AA Index'), n => n.toLocaleString(), {
        type:'value', show:!!rated.length, nameLocation:'end', nameGap:12,
        nameTextStyle:{color:theme.tc,fontFamily:theme.fontFamily,fontSize:11.5,align:'left'}}),
      {gridIndex:1,type:'category',data:formats.map(f => f.toUpperCase()),inverse:true,
        name:'Unrated',nameLocation:'start',nameGap:3,
        nameTextStyle:{color:theme.tc,fontFamily:theme.fontFamily,fontSize:11,align:'right',padding:[0,8,0,0]},
        axisLabel:{color:theme.tc,fontFamily:theme.fontFamily,fontSize:10},
        splitLine:{show:true,lineStyle:{color:theme.gc}},axisTick:{show:false},axisLine:{show:false}}],
    series
  },true);
  if (sideLabels) chart.setOption({graphic:labelColumn(theme, best, color, scoreText)});
  // Too narrow for the column: list the frontier below instead of dropping its names.
  renderLabelTable(best, key, unit, color, scoreText, !sideLabels);
}

// Table labels: the frontier models in a readout under the chart, like the
// calculator's "Labels: Table"; hovering a row highlights its point.
function renderLabelTable(best, key, unit, color, scoreText, show) {
  const root = byId('labelTable');
  root.hidden = !show || !best.length;
  if (root.hidden) return root.replaceChildren();
  const e = escapeTooltipHtml;
  const head = ['Model','Format','Users','tok/s per user',unit,'Reference','Est. loss','Layout'];
  root.innerHTML = '<table class="dc-read"><thead><tr>' + head.map(h => `<th>${e(h)}</th>`).join('') +
    '</tr></thead><tbody>' + best.map((r,i) => `<tr data-i="${i}">` +
      `<td><i style="background:${color(r.precision)}"></i>${e((r.predicted || r.adjusted ? '≈ ' : '') + r.name)}</td>` +
      [r.precision.toUpperCase(), r.users, r.speed.toFixed(2), scoreText(r).replace(unit + ' ', ''),
        r.reference, r.loss[key], r.layout].map(v => `<td>${e(v ?? '—')}</td>`).join('') +
      '</tr>').join('') + '</tbody></table>';
  root.querySelectorAll('tr[data-i]').forEach(tr => {
    const dataIndex = Number(tr.dataset.i);
    tr.onmouseenter = () => chart.dispatchAction({type:'highlight', seriesIndex:2, dataIndex});
    tr.onmouseleave = () => chart.dispatchAction({type:'downplay', seriesIndex:2, dataIndex});
  });
}

// Frontier models listed right of the plot with dotted leaders, like the
// calculator's user charts: every frontier model stays named without overlap.
function labelColumn(theme, best, color, scoreText) {
  const rect = chart.getModel().getComponent('grid', 0).coordinateSystem.getRect();
  const colX = rect.x + rect.width + 22;
  // Two-line labels (name, then format · users · score) need about 27px each.
  const fit = rect.height / Math.max(1, best.length - 1);
  const roomy = fit >= 27;
  const gap = roomy ? Math.min(31, fit) : Math.max(14, fit);
  const items = best.map((r,i) => {
    const [px, py] = chart.convertToPixel({seriesIndex:2}, chart.getOption().series[2].data[i].value);
    return {r, px, py, ly:py};
  }).sort((a,b) => a.py - b.py || a.px - b.px);
  for (let i = 1; i < items.length; i++) items[i].ly = Math.max(items[i].ly, items[i-1].ly + gap);
  const over = items.at(-1).ly - (rect.y + rect.height);
  if (over > 0) items.forEach(it => { it.ly -= over; });
  for (let i = items.length - 2; i >= 0; i--) items[i].ly = Math.min(items[i].ly, items[i+1].ly - gap);
  return items.flatMap(({r, px, py, ly}) => [
    {type:'polyline', silent:true, z:1,
      shape:{points:[[px + 6, py], [colX - 14, py], [colX - 4, ly]]},
      style:{stroke:color(r.precision), lineWidth:1, lineDash:[2,3], fill:'none', opacity:0.6}},
    {type:'text', silent:true, x:colX, y:ly - (roomy ? 14 : 7),
      style:{
        text:`{n|${(r.predicted || r.adjusted ? '≈ ' : '') + r.name}}` +
          (roomy ? `\n{s|${r.precision.toUpperCase()} · ${r.users} users · ${scoreText(r)}}` : ''),
        width:210, overflow:'truncate',
        rich:{
          n:{fill:color(r.precision), fontFamily:theme.fontFamily, fontSize:11.5, fontWeight:600, lineHeight:15},
          s:{fill:theme.tc, fontFamily:theme.fontFamily, fontSize:10.5, lineHeight:13},
        }}},
  ]);
}
floorInput.oninput = () => {
  request?.abort();
  rows = [];
  displayMessage('Checking model capacity…');
  clearTimeout(timer);
  timer = setTimeout(refresh,250);
};
byId('chartControls').onclick = event => {
  const target = event.target.closest('[data-labels], .dc-chip');
  if (!target) return;
  if (target.dataset.labels) labelMode = target.dataset.labels;
  else press(target, !pressed(target));
  updateLink();
  render();
};
metric.onclick = event => {
  const btn = event.target.closest('[data-metric]');
  if (!btn || btn.dataset.metric === metricKey) return;
  metricKey = btn.dataset.metric;
  syncMetricButtons();
  updateLink();
  render();
};
matchMedia('(prefers-color-scheme: dark)').addEventListener('change',render);
// Canvas text does not reflow when web fonts arrive, so redraw once they have.
if (document.fonts) Promise.all(["11px 'IBM Plex Sans'","600 11px 'IBM Plex Sans'"].map(f => document.fonts.load(f)))
  .then(() => rows.length && render());
refresh();
