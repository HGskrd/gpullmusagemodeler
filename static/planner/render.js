function renderChart(data) {
  lastChartData = data;
  setChartCaption('');
  showDecisionExtras(false);
  const notice = document.getElementById('chartNotice');
  if (notice) {
    notice.textContent = data.notices?.join(' ') || '';
    notice.hidden = !notice.textContent;
  }
  updateChartAccessibleSummary(data);
  disposeChart();
  chartRerenderOnResize = false;
  const el = document.getElementById('mc');
  if (!el || !window.echarts) return;

  const theme = chartTheme();
  const datasets = normalizeDatasets(data.datasets, theme.dk);
  chart = echarts.init(el);

  const fmtBatch = v => v >= 1e3 ? (v/1e3).toFixed(v >= 1e4 ? 0 : 1).replace('.0', '')+'k' : Math.round(v);
  const fmtUserTok = v => v >= 100 ? Math.round(v).toLocaleString() : v >= 10 ? v.toFixed(1) : v.toFixed(2);
  const fmtRate = v => v >= 100 ? Math.round(v).toLocaleString() : v >= 10 ? v.toFixed(1) : v.toFixed(2);

  const narrowChart = el.clientWidth < 600;

  // Keep unmeasured quality off the quality axes. Capacity remains available
  // as a separate text readout, or as bars when no rated series are selected.
  const capacityOnly = data.capacity_only || [];
  const capacityRoot = document.getElementById('chartCapacityOnly');
  if (capacityRoot) {
    capacityRoot.replaceChildren();
    capacityRoot.hidden = !capacityOnly.length || !datasets.length;
    capacityOnly.forEach(row => {
      const item = document.createElement('p');
      item.textContent = `${row.label}: ${Number(row.capacity).toLocaleString()} ${row.unit}. Quality unavailable; capacity estimate only.`;
      capacityRoot.appendChild(item);
    });
  }
  if (!datasets.length && capacityOnly.length) {
    chart.setOption({
      ...baseOption(theme, params => {
        const row = capacityOnly[params.dataIndex];
        return `${escapeTooltipHtml(row.label)}<br>${Number(row.capacity).toLocaleString()} ${escapeTooltipHtml(row.unit)}<br>${escapeTooltipHtml(row.hardware)}<br>${escapeTooltipHtml(row.note)}`;
      }, 'item'),
      grid: { top: 30, right: 36, bottom: 48, left: 22, containLabel: true },
      xAxis: axisCommon(theme, capacityOnly[0].unit, fmtRate, { type: 'value', min: 0 }),
      yAxis: axisCommon(theme, '', v => v, {
        type: 'category', data: capacityOnly.map(row => row.label),
      }),
      series: [{ type: 'bar', barMaxWidth: 28,
        data: capacityOnly.map(row => ({ value: row.capacity, itemStyle: { color: row.color } })),
      }],
    });
    setChartCaption('Capacity estimates only. No compatible published quality score is available for these checkpoints.');
    return;
  }

  if (data.mode === 'userpareto' || data.mode === 'usercapacity') {
    renderUserChart(data, el, theme, datasets, { fmtBatch, fmtUserTok, narrowChart });
    return;
  }

  if (data.mode === 'caching') {
    renderCachingChart(data, theme, datasets);
    return;
  }

  if (data.mode === 'decision') {
    renderDecisionChart(data, el, theme);
    return;
  }

  if (data.mode === 'processingpareto') {
    chart.setOption({
      ...baseOption(theme, paramsArr => {
        if (!Array.isArray(paramsArr) || !paramsArr.length) return '';
        const xVal = Number(paramsArr[0].axisValue ?? paramsArr[0].data?.value?.[0]);
        let html = axisHeader(theme, 'Batch size', fmtBatch(xVal));
        [...paramsArr]
          .sort((a, b) => (b.data?.raw?.y ?? -Infinity) - (a.data?.raw?.y ?? -Infinity))
          .forEach(p => {
            const raw = p.data?.raw;
            const yStr = raw?.y != null ? `${fmtRate(Number(raw.y))} req/s` : raw?.unavailable_reason === 'context_limit' ? 'Context limit exceeded' : 'Unavailable (memory or execution limits)';
            const detail = raw?.y != null ? ` <span style="color:${theme.tc};font-size:10px;">avg in ${Number(raw.in_len).toLocaleString()} / out ${Number(raw.out_len).toLocaleString()} · ${Number(raw.tps).toLocaleString()} tok/s</span>` : '';
            const oom = raw?.y == null;
            html += `<div style="display:flex;flex-wrap:wrap;align-items:center;gap:7px;padding:2px 0;font-family:${theme.fontFamily};font-size:11px;">` +
              `<span style="display:inline-block;width:10px;height:2.5px;border-radius:2px;background:${p.color};flex-shrink:0;"></span>` +
              `<span style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:140px;color:${theme.text};">${escapeTooltipHtml(p.seriesName)}</span>` +
              `<span style="margin-left:4px;text-align:right;font-weight:600;color:${oom ? 'var(--red)' : theme.text};">${yStr}${detail}</span>` +
              `</div>`;
            html += hardwareDisclosureHtml(p, theme);
            html += specDisclosureHtml(p, theme);
          });
        return html;
      }, 'axis'),
      grid: { top: 58, right: 18, bottom: 48, left: 22, containLabel: true },
      legend: {
        show: true,
        type: 'scroll',
        top: 0,
        left: 8,
        right: 8,
        height: 36,
        icon: 'roundRect',
        itemWidth: 16,
        itemHeight: 5,
        textStyle: { color: theme.tc, fontFamily: theme.fontFamily, fontSize: 10 },
        pageIconColor: theme.tc,
        pageTextStyle: { color: theme.tc, fontFamily: theme.fontFamily, fontSize: 10 },
      },
      xAxis: axisCommon(theme, 'Batch size', v => fmtBatch(Number(v)), {
        type: 'log',
        min: 1,
        max: data.x_max,
        nameGap: 30,
      }),
      yAxis: axisCommon(theme, 'Requests/sec', fmtRate, {
        type: 'log',
        nameGap: 52,
      }),
      series: datasets.map(ds => makeSeries(ds, true)),
    });
    return;
  }

  if (data.mode === 'realtime') {
    chart.setOption({
      ...baseOption(theme, paramsArr => {
        if (!Array.isArray(paramsArr) || !paramsArr.length) return '';
        const xVal = Number(paramsArr[0].axisValue ?? paramsArr[0].data?.value?.[0]);
        let html = axisHeader(theme, 'Concurrent streams', fmtBatch(xVal));
        [...paramsArr]
          .sort((a, b) => (b.data?.raw?.y ?? -Infinity) - (a.data?.raw?.y ?? -Infinity))
          .forEach(p => {
            const raw = p.data?.raw;
            const ok = raw?.y != null && Number(raw.y) >= 1;
            const yStr = raw?.y != null ? `${Number(raw.y).toFixed(2)}× real-time` : 'OOM';
            const detail = raw?.y != null
              ? ` <span style="color:${theme.tc};font-size:10px;">max ${fmtBatch(Number(raw.max_users || 0))} users · ${Number(raw.per_user_tps || 0).toFixed(1)} tok/s/user · ${Number(raw.step_ms || 0).toFixed(1)}ms step</span>`
              : '';
            html += `<div style="display:flex;flex-wrap:wrap;align-items:center;gap:7px;padding:2px 0;font-family:${theme.fontFamily};font-size:11px;">` +
              `<span style="display:inline-block;width:10px;height:2.5px;border-radius:2px;background:${p.color};flex-shrink:0;"></span>` +
              `<span style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:140px;color:${theme.text};">${escapeTooltipHtml(p.seriesName)}</span>` +
              `<span style="margin-left:4px;text-align:right;font-weight:600;color:${raw?.y == null ? 'var(--red)' : (ok ? theme.text : 'var(--amber)')};">${yStr}${detail}</span>` +
              `</div>`;
            html += hardwareDisclosureHtml(p, theme);
          });
        return html;
      }, 'axis'),
      xAxis: axisCommon(theme, 'Concurrent realtime users', v => fmtBatch(Number(v)), {
        type: 'log',
        min: 1,
        max: data.x_max,
        nameGap: 30,
      }),
      yAxis: axisCommon(theme, 'Real-time factor', v => v >= 10 ? v.toFixed(0) + '×' : v.toFixed(2) + '×', {
        type: 'log',
        min: 0.1,
        nameGap: 54,
      }),
      series: datasets.map((ds, idx) => ({
        ...makeSeries(ds, true),
        markLine: idx === 0 ? {
          silent: true,
          symbol: 'none',
          label: { color: theme.tc, formatter: '1× realtime' },
          lineStyle: { color: theme.tc, width: 1, type: 'dashed', opacity: 0.55 },
          data: [{ yAxis: 1 }],
        } : undefined,
      })),
    });
    return;
  }

  if (data.mode === 'asrquality') {
    const fmtWer = v => `${Number(v).toFixed(1)}%`;
    chart.setOption({
      ...baseOption(theme, params => {
        const raw = params.data?.raw;
        if (!raw) return '';
        const isStreaming = raw.asr_mode !== 'non-streaming';
        const markerStyle = isStreaming
          ? `border-radius:50%;background:${params.color};`
          : `transform:rotate(45deg);background:${params.color};`;
        let html = axisHeader(theme, 'WER', `${fmtWer(raw.wer)} · ${raw.language || 'Benchmark'}`);
        html += `<div style="display:flex;flex-wrap:wrap;align-items:center;gap:7px;padding:2px 0;font-family:${theme.fontFamily};font-size:11px;">` +
          `<span style="display:inline-block;width:10px;height:10px;${markerStyle}flex-shrink:0;"></span>` +
          `<span style="flex:1;min-width:0;color:${theme.text};">${escapeTooltipHtml(params.seriesName)}</span>` +
          `<span style="margin-left:8px;font-weight:600;color:${theme.text};">${fmtBatch(Number(raw.max_users))} streams</span>` +
          `</div>`;
        html += hardwareDisclosureHtml(params, theme);
        html += `<div style="margin-top:5px;font-size:10px;color:${theme.tc};">${isStreaming ? 'Streaming ASR' : 'Non-streaming ASR'}</div>`;
        if (raw.source) html += `<div style="margin-top:5px;font-size:10px;color:${theme.tc};">${raw.source}</div>`;
        if (raw.placeholder) html += `<div style="margin-top:5px;font-size:10px;color:var(--amber);">Placeholder WER - not yet sourced</div>`;
        return html;
      }, 'item'),
      legend: {
        show: true, type: 'scroll', top: 0, left: 8, right: 8, height: 24,
        icon: 'roundRect', itemWidth: 16, itemHeight: 5,
        textStyle: { color: theme.tc, fontFamily: theme.fontFamily, fontSize: 10 },
        pageIconColor: theme.tc,
      },
      grid: { top: 34, right: 22, bottom: 48, left: 22, containLabel: true },
      xAxis: axisCommon(theme, 'WER % (lower is better)', fmtWer, {
        type: 'value',
        min: 0,
        nameGap: 30,
      }),
      yAxis: axisCommon(theme, 'Max concurrent streams @ ≥1× realtime', v => fmtBatch(Number(v)), {
        type: 'log',
        min: 1,
        nameGap: 52,
      }),
      series: (data.datasets || []).map((ds, idx) => {
        const placeholder = Boolean(ds._placeholder);
        const isStreaming = ds._asrStreaming !== false;
        return {
          id: ds._seriesId || `asrquality-${idx}`,
          name: ds.label,
          type: 'line',
          showSymbol: true,
          symbol: isStreaming ? 'circle' : 'diamond',
          symbolSize: isStreaming ? 11 : 12,
          data: (ds.data || []).map(p => ({
            value: [Number(p.x), Number(p.y)],
            raw: p,
            hardware: ds.hardware || '',
          })),
          lineStyle: { color: ds.borderColor, width: Number(ds.borderWidth || 2), type: dashStyle(ds.borderDash), opacity: 0.55 },
          itemStyle: placeholder
            ? { color: 'transparent', borderColor: ds.borderColor, borderWidth: 2 }
            : { color: ds.borderColor, borderColor: 'rgba(255,255,255,0.75)', borderWidth: 1.5 },
          emphasis: { focus: 'series', symbolSize: 14 },
          blur: { lineStyle: { opacity: 0.08 }, itemStyle: { opacity: 0.15 } },
        };
      }),
    });
    return;
  }

  if (data.mode === 'embedquality') {
    const fmtQuality = v => Number(v).toFixed(2);
    const qualityMin = Number.isFinite(Number(data.y_min)) ? Number(data.y_min) : 0;
    const qualityMax = Number.isFinite(Number(data.y_max)) ? Number(data.y_max) : 1;
    const fmtBytes = v => {
      const n = Number(v);
      if (!isFinite(n) || n <= 0) return '0 B';
      if (n >= 1e9) return (n / 1e9).toFixed(2) + ' GB';
      if (n >= 1e6) return (n / 1e6).toFixed(2) + ' MB';
      if (n >= 1e3) return (n / 1e3).toFixed(1) + ' kB';
      return Math.round(n) + ' B';
    };
    // Dot size encodes bytes-per-doc. Sqrt scaling so area scales with cost
    // without late-interaction dots dwarfing single-vector ones off-screen.
    const dotSize = bytes => {
      const n = Math.max(Number(bytes) || 0, 0);
      return Math.max(8, Math.min(32, 8 + Math.sqrt(n / 100)));
    };
    chart.setOption({
      ...baseOption(theme, params => {
        const raw = params.data?.raw;
        if (!raw) return '';
        let html = axisHeader(theme, 'Peak throughput', `${fmtRate(Number(raw.docs_per_second))} docs/s`);
        html += `<div style="display:flex;flex-wrap:wrap;align-items:center;gap:7px;padding:2px 0;font-family:${theme.fontFamily};font-size:11px;">` +
          `<span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:${params.color};flex-shrink:0;"></span>` +
          `<span style="flex:1;min-width:0;color:${theme.text};">${escapeTooltipHtml(params.seriesName)}</span>` +
          `<span style="margin-left:8px;font-weight:600;color:${theme.text};">${raw.quality_metric || 'quality'} ${fmtQuality(raw.quality)}</span>` +
          `</div>`;
        html += hardwareDisclosureHtml(params, theme);
        const vpi = Number(raw.vectors_per_input || 1);
        const multiVec = vpi > 1 ? ` · ${vpi.toLocaleString()} vec/doc → ${fmtRate(Number(raw.vectors_per_second || 0))} vec/s` : '';
        html += `<div style="margin-top:4px;font-size:10px;color:${theme.tc};">` +
          `${fmtBytes(raw.bytes_per_doc)} / doc · ${Number(raw.output_mb_s || 0).toFixed(1)} MB/s output${multiVec}` +
          `</div>`;
        html += `<div style="font-size:10px;color:${theme.tc};">` +
          `peak batch ${fmtBatch(Number(raw.peak_batch))} · seq ${Number(raw.seq_len || 0).toLocaleString()} tok · ${raw.mode || ''}` +
          `</div>`;
        if (raw.source) html += `<div style="margin-top:5px;font-size:10px;color:${theme.tc};">${raw.source}</div>`;
        if (raw.uses_decontaminated_beir) {
          if (Number.isFinite(Number(raw.published_quality))) {
            html += `<div style="margin-top:5px;font-size:10px;color:${theme.tc};">Published retrieval comparison ${fmtQuality(raw.published_quality)}</div>`;
          }
        } else {
          html += `<div style="margin-top:5px;font-size:10px;color:${theme.tc};">Decontaminated BEIR not sourced</div>`;
        }
        if (raw.placeholder) html += `<div style="margin-top:5px;font-size:10px;color:var(--amber);">Placeholder quality - not yet sourced</div>`;
        return html;
      }, 'item'),
      legend: {
        show: true, type: 'scroll', top: 0, left: 8, right: 8, height: 24,
        icon: 'circle', itemWidth: 10, itemHeight: 10,
        textStyle: { color: theme.tc, fontFamily: theme.fontFamily, fontSize: 10 },
        pageIconColor: theme.tc,
      },
      grid: { top: 34, right: 22, bottom: 48, left: 22, containLabel: true },
      xAxis: axisCommon(theme, 'Peak docs/sec (higher is better)', fmtRate, {
        type: 'log',
        nameGap: 30,
      }),
      yAxis: axisCommon(theme, 'Retrieval quality (higher is better)', fmtQuality, {
        type: 'value',
        min: qualityMin,
        max: qualityMax,
        nameGap: 38,
      }),
      series: (() => {
        const modelSeries = (data.datasets || []).map(ds => {
          const placeholder = Boolean(ds._placeholder);
          return {
            name: ds.label,
            type: 'scatter',
            symbol: 'circle',
            data: (ds.data || []).map(p => ({
              value: [Number(p.x), Number(p.y)],
              raw: p,
              hardware: ds.hardware || '',
              symbolSize: dotSize(p.bytes_per_doc),
            })),
            itemStyle: placeholder
              ? { color: 'transparent', borderColor: ds.borderColor, borderWidth: 2 }
              : { color: ds.borderColor, borderColor: 'rgba(255,255,255,0.75)', borderWidth: 1.5 },
            emphasis: { focus: 'series', scale: 1.2 },
            blur: { itemStyle: { opacity: 0.15 } },
          };
        });
        // Pareto frontier: a point (x, y) dominates another if it has both higher
        // docs/s and higher quality. Sort by x descending, keep points whose y
        // strictly exceeds the running max — those are non-dominated.
        const allPoints = [];
        (data.datasets || []).forEach(ds => (ds.data || []).forEach(p => {
          const x = Number(p.x), y = Number(p.y);
          if (Number.isFinite(x) && Number.isFinite(y)) allPoints.push([x, y]);
        }));
        allPoints.sort((a, b) => b[0] - a[0]);
        const frontier = [];
        let bestY = -Infinity;
        for (const pt of allPoints) {
          if (pt[1] > bestY) { frontier.push(pt); bestY = pt[1]; }
        }
        frontier.reverse(); // draw left-to-right
        if (frontier.length >= 2) {
          modelSeries.push({
            name: 'Pareto frontier',
            type: 'line',
            data: frontier.map(([x, y]) => ({ value: [x, y] })),
            showSymbol: false,
            lineStyle: { color: theme.tc, width: 1.25, type: 'dashed', opacity: 0.7 },
            tooltip: { show: false },
            silent: true,
            z: 1,
          });
        }
        return modelSeries;
      })(),
    });
    return;
  }
}
