const byId = id => document.getElementById(id);
const picker = byId('picker');
const hardware = byId('hardware');
const floorInput = byId('floor');
const metric = byId('metric');
const plot = byId('plot');
let gpu = 'H100', count = 8, rows = [], chart, request, timer;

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
  plot.hidden = byId('legend').hidden = document.querySelector('.results').hidden = true;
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
    hardware.textContent = data.hardware;
    rows = data.rows;
    if (!rows.length) return displayMessage('No models meet this speed. Lower the minimum or choose more hardware.');
    render();
  } catch (error) {
    if (!signal.aborted) displayMessage('Could not load results. Change the speed or hardware to retry.');
  }
}

function render() {
  if (!rows.length) return;
  const key = metric.value;
  const rated = rows.filter(r => r[key] != null).sort((a,b) => b.users-a.users || b[key]-a[key]);
  const missing = rows.filter(r => r[key] == null);
  const best = [];
  for (const r of rated) {
    if (!best.length || r[key] > best.at(-1)[key]) best.push(r);
  }
  best.reverse();
  byId('status').textContent = rows.length + ' models meet the minimum · ' + rated.length + ' scored';
  byId('legend').hidden = !rated.length;
  plot.hidden = document.querySelector('.results').hidden = false;
  const body = byId('rows');
  body.replaceChildren();
  for (const r of [...rated.sort((a,b) => b[key]-a[key]), ...missing.sort((a,b) => b.users-a.users)]) {
    const row = body.insertRow();
    for (const v of [r.name,r.users,r.speed.toFixed(2),r.elo,r.aa,r.layout,r.artifact,r.variant]) {
      row.insertCell().textContent = v || '—';
    }
  }
  if (!chart) {
    chart = echarts.init(plot);
    new ResizeObserver(() => {
      chart.resize();
      chart.setOption({series:[{}, {}, {label:{show:plot.clientWidth>600}}]});
    }).observe(plot);
  }
  const css = getComputedStyle(document.body);
  const color = name => css.getPropertyValue('--' + name).trim();
  const max = Math.max(...rows.map(r => r.users));
  const log = max > 100;
  const x = users => log ? Math.log2(users) : users;
  const start = log ? Math.max(0, Math.floor(x(Math.min(...rows.map(r => r.users)))) - 1) : 1;
  const point = r => ({name:r.name, value:[x(r.users),r[key] ?? 0], row:r});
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
    {type:'scatter', data:rated.map(point), symbolSize:9, itemStyle:{color:color('acc')}},
    {type:'scatter', data:best.map(point), symbolSize:11, itemStyle:{color:color('acc2'),opacity:1},
      label:{show:plot.clientWidth>600, formatter:'{b}', position:'top',distance:12,color:color('fg0'),fontSize:11},
      labelLayout:({labelRect}) => ({hideOverlap:true, x:Math.min(labelRect.x,plot.clientWidth-labelRect.width-4), y:labelRect.y-5, verticalAlign:'top', align:'left'})},
    {type:'scatter',xAxisIndex:1,yAxisIndex:1,data:missing.map(point),symbolSize:7,itemStyle:{color:color('fg2')}}
  ];
  chart.setOption({
    animation:false, textStyle:{color:color('fg1'),fontFamily:'IBM Plex Sans'},
    grid:[{left:66,right:34,top:50,bottom:94},{left:66,right:34,height:24,bottom:59}],
    xAxis:[{...axis,axisLabel:{show:false}}, {...axis,gridIndex:1,name:'Concurrent users' + (log?' (log scale)':''),nameLocation:'middle',nameGap:30}],
    yAxis:[{type:'value',scale:true,show:!!rated.length,name:metric.selectedOptions[0].text,nameLocation:'end',
      nameTextStyle:{align:'left'},splitLine:{lineStyle:{color:color('b1')}}},
      {gridIndex:1,type:'category',data:['Unrated'],axisTick:{show:false},axisLine:{show:false}}],
    tooltip:{trigger:'item',confine:true,renderMode:'richText',formatter:({data}) => {
      const r = data.row;
      return r.name+'\n'+r.users+' users · '+r.speed.toFixed(2)+' tok/s each\n'+
        (r[key] == null ? 'Unrated' : metric.selectedOptions[0].text+' '+r[key])+'\n'+r.layout+'\n'+r.artifact;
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
metric.onchange = render;
matchMedia('(prefers-color-scheme: dark)').addEventListener('change',render);
refresh();
