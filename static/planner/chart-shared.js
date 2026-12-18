function disposeChart() {
  if (chart) {
    chart.dispose();
    chart = null;
  }
}

function normalizeDatasets(datasets, dk) {
  return (datasets || []).map(ds => {
    if (!ds._isAggregate) return ds;
    return {
      ...ds,
      borderColor: dk ? '#ddd' : '#222',
      backgroundColor: dk ? 'rgba(255,255,255,0.04)' : 'rgba(0,0,0,0.03)',
    };
  });
}

function dashStyle(borderDash) {
  return borderDash && borderDash.length ? 'dashed' : 'solid';
}

function makeSeries(ds, showPoints) {
  const lw = Number(ds.borderWidth || 2);
  return {
    name: ds.label,
    type: 'line',
    data: (ds.data || []).map(point => ({
      value: [Number(point.x), point.y == null ? null : Number(point.y)],
      raw: point,
      hardware: ds.hardware || '',
      specDisclosure: ds.spec_disclosure || '',
      draftLabel: ds.draft_label,
    })),
    connectNulls: Boolean(ds.spanGaps),
    showSymbol: Boolean(showPoints),
    symbol: 'circle',
    symbolSize: 5,
    smooth: Number(ds.tension || 0),
    lineStyle: {
      color: ds.borderColor,
      width: lw,
      type: dashStyle(ds.borderDash),
    },
    itemStyle: {
      color: ds.borderColor,
      borderColor: 'rgba(255,255,255,0.75)',
      borderWidth: 1.5,
    },
    areaStyle: ds.fill ? { color: ds.backgroundColor || ds.borderColor } : undefined,
    emphasis: {
      focus: 'series',
      symbolSize: 8,
      lineStyle: { width: lw + 1.5 },
      itemStyle: { borderWidth: 2 },
    },
    blur: {
      lineStyle: { opacity: 0.1 },
      itemStyle: { opacity: 0.1 },
    },
  };
}

function specDisclosure(p) {
  const raw = p?.data?.raw || {};
  if (raw.spec_method === 'off') return 'Off';
  if (raw.spec_auto && !raw.spec_k) {
    const candidate = raw.spec_candidate_k
      ? `k=${raw.spec_candidate_k} gives ${Number(raw.spec_candidate_speedup).toFixed(2)}×`
      : 'no feasible depth';
    return `${p.data.draftLabel || 'Auto'} → Off · ${candidate}`;
  }
  if (raw.spec_method && raw.spec_k) {
    const choice = p.data.draftLabel || raw.spec_method;
    const depth = raw.spec_auto ? ` → k=${raw.spec_k}` : '';
    const alpha = raw.spec_alpha == null ? '' : ` · α ${(Number(raw.spec_alpha) * 100).toFixed(0)}%`;
    const source = raw.spec_alpha_source ? ` (${raw.spec_alpha_source})` : '';
    const speedup = raw.spec_speedup == null ? '' : ` · ${Number(raw.spec_speedup).toFixed(2)}× vs Off`;
    return `${choice}${depth}${alpha}${source}${speedup}`;
  }
  return p?.data?.specDisclosure || '';
}

function specDisclosureHtml(p, theme) {
  const disclosure = specDisclosure(p);
  return disclosure
    ? `<div style="margin:0 0 3px 17px;color:${theme.tc};font-size:9px;">Spec: ${escapeTooltipHtml(disclosure)}</div>`
    : '';
}

function hardwareDisclosureHtml(p, theme) {
  const hardware = p?.data?.hardware;
  return hardware
    ? `<div style="margin:0 0 2px 17px;color:${theme.tc};font-family:${theme.fontFamily};font-size:8px;line-height:1.25;">${escapeTooltipHtml(hardware)}</div>`
    : '';
}

function updateChartAccessibleSummary(data) {
  const root = document.getElementById('chartAccessibleSummary');
  const chartEl = document.getElementById('mc');
  if (!root || !chartEl) return;
  const modeLabels = {
    userpareto: 'User Pareto', usercapacity: 'User Capacity', processingpareto: 'Processing Pareto',
    decision: 'Decision response time', embedquality: 'Embedding Quality', asrquality: 'ASR Quality',
    realtime: 'Realtime capacity', caching: 'Prompt caching (prototype)',
  };
  const modeLabel = modeLabels[data?.mode] || 'Performance estimate';
  const datasets = Array.isArray(data?.datasets) ? data.datasets : [];
  chartEl.setAttribute('aria-label', `${modeLabel} chart with ${datasets.length} model series. A text summary follows.`);
  root.replaceChildren();
  const heading = document.createElement('h3');
  heading.textContent = `${modeLabel} chart summary`;
  root.appendChild(heading);
  if (!datasets.length) {
    const empty = document.createElement('p');
    empty.textContent = data.capacity_only?.length
      ? data.capacity_only.map(row => `${row.label}: ${Number(row.capacity).toLocaleString()} ${row.unit}; quality unavailable.`).join(' ')
      : data.notices?.join(' ') || 'No deployed model data is available for this chart.';
    root.appendChild(empty);
    return;
  }
  const list = document.createElement('ul');
  datasets.forEach(ds => {
    const points = (ds.data || []).filter(point => point.y != null && Number.isFinite(Number(point.x)) && Number.isFinite(Number(point.y)));
    const item = document.createElement('li');
    if (!points.length) {
      item.textContent = `${ds.label}: no feasible points.`;
    } else {
      const xs = points.map(point => Number(point.x));
      const ys = points.map(point => Number(point.y));
      item.textContent = `${ds.label}: ${points.length} points; x range ${Math.min(...xs).toLocaleString()} to ${Math.max(...xs).toLocaleString()}, y range ${Math.min(...ys).toLocaleString()} to ${Math.max(...ys).toLocaleString()}.`;
    }
    list.appendChild(item);
  });
  root.appendChild(list);
}

function setChartCaption(text) {
  const el = document.getElementById('chartCaption');
  if (!el) return;
  el.textContent = text || '';
  el.hidden = !text;
}
