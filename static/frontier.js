const byId = id => document.getElementById(id);
const picker = byId('picker');
const hardware = byId('hardware');
const floorInput = byId('floor');
const metric = byId('metric');
const plot = byId('plot');
const initial = new URLSearchParams(location.search);
let gpu = initial.get('gpu') || 'H100', count = Number(initial.get('count')) || 8;
let rows = [], chart, request, timer;
metric.value = initial.get('metric') === 'aa' ? 'aa' : 'elo';
for (const id of ['loss','estimates']) byId(id).checked = initial.get(id) !== 'off';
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
  byId('status').textContent = message;
  plot.hidden = byId('legend').hidden = byId('rows').closest('.results').hidden = true;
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
  const params = new URLSearchParams({gpu, count, floor:floorInput.value, metric:metric.value});
  for (const id of ['loss','estimates']) if (!byId(id).checked) params.set(id, 'off');
  history.replaceState(null, '', location.pathname + '?' + params);
}

function render() {
  const key = metric.value;
  const include = byId('estimates').checked;
  const adjust = byId('loss').checked;
  const unit = key === 'elo' ? 'Elo' : 'AA';
  byId('scoreLabel').textContent = unit;
  byId('eloCalibration').hidden = key !== 'elo';
  byId('aaCalibration').hidden = key !== 'aa';
  if (!rows.length) return;
  const formats = [...byId('formats').querySelectorAll('input[value]:checked')].map(input => input.value);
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
    new ResizeObserver(() => {
      chart.resize();
      chart.setOption({series:[{}, {}, {label:{show:plot.clientWidth>600}}]});
    }).observe(plot);
  }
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
  const point = r => {
    const peers = groups.get(r.users + '/' + (r[key] ?? r.precision));
    const offset = (peers.indexOf(r) - (peers.length - 1) / 2) * Math.min(7, 32 / peers.length);
    return {
      name:(r.predicted || r.adjusted ? '≈ ' : '') + r.name + ' · ' + r.precision.toUpperCase(),
      value:[x(r.users),r[key] ?? formats.indexOf(r.precision)], row:r,
      symbol:r.predicted ? 'diamond' : 'circle',
      symbolOffset:[offset,0], itemStyle:{color:color(r.precision)}
    };
  };
  const stripHeight = formats.length * 18;
  // Hold each score through the last user the corresponding model can serve.
  const line = best.flatMap((r,i) => [[i ? x(best[i-1].users) : start,r[key]],[x(r.users),r[key]]]);
  const axis = {
    type:'value', min:start, max:log ? Math.ceil(x(max)+0.1) : Math.max(2,max+1),
    minInterval:1, interval:log ? 1 : undefined,
    axisLabel:{hideOverlap:true,formatter:n => (log ? 2**n : n).toLocaleString()},
    splitLine:{lineStyle:{color:color('b1')}}
  };
  const series = [
    {type:'line', data:line, symbol:'none', silent:true, lineStyle:{color:color('acc2'),width:2}},
    {type:'scatter', data:rated.filter(r => !best.includes(r)).map(point), symbolSize:8},
    {type:'scatter', data:best.map(point), symbolSize:11, itemStyle:{borderColor:color('acc2'),borderWidth:2,opacity:1},
      label:{show:plot.clientWidth>600, formatter:'{b}', position:'top',distance:12,color:color('fg0'),fontSize:11},
      labelLayout:({labelRect}) => ({hideOverlap:true, x:Math.max(4,Math.min(labelRect.x,plot.clientWidth-labelRect.width-4)), y:labelRect.y-5, verticalAlign:'top', align:'left'})},
    {type:'scatter',xAxisIndex:1,yAxisIndex:1,data:missing.map(point),symbolSize:6}
  ];
  chart.setOption({
    animation:false, textStyle:{color:color('fg1'),fontFamily:'IBM Plex Sans'},
    grid:[{left:66,right:34,top:50,bottom:stripHeight+80},{left:66,right:34,height:stripHeight,bottom:53}],
    xAxis:[{...axis,axisLabel:{show:false}}, {...axis,gridIndex:1,name:'Concurrent users' + (log?' (log scale)':''),nameLocation:'middle',nameGap:30}],
    yAxis:[{type:'value',scale:true,show:!!rated.length,name:metric.selectedOptions[0].text,nameLocation:'end',nameGap:31,
      nameTextStyle:{align:'left'},splitLine:{lineStyle:{color:color('b1')}}},
      {gridIndex:1,type:'category',data:formats.map(f => f.toUpperCase()),inverse:true,name:'Unrated',nameLocation:'start',
        nameGap:3,nameTextStyle:{align:'right',padding:[0,8,0,0]},axisLabel:{fontSize:10},axisTick:{show:false},axisLine:{show:false}}],
    tooltip:{trigger:'item',confine:true,renderMode:'richText',formatter:({data}) => {
      const r = data.row;
      const score = r[key] == null ? 'Unrated' : unit + ' ' + r[key] +
        (r.adjusted ? ' (≈' + r.reference + ' − ' + r.loss[key] + ')' : '');
      const basis = r.loss[key] == null ? 'No loss estimate' : r.loss.basis.split(' · ').join('\n');
      return [data.name,r.users+' users · '+r.speed.toFixed(2)+' tok/s each',
        score,adjust ? basis : 'Quantization adjustment off',r.layout,
        ...r.artifact.split(' · '),...(r.prediction?.sources || [])].join('\n');
    }},
    series
  },true);
}
floorInput.oninput = () => {
  request?.abort();
  rows = [];
  displayMessage('Checking model capacity…');
  clearTimeout(timer);
  timer = setTimeout(refresh,250);
};
byId('formats').onchange = metric.onchange = () => {
  updateLink();
  render();
};
matchMedia('(prefers-color-scheme: dark)').addEventListener('change',render);
refresh();
