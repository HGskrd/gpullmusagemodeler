/* Shared ECharts look: theme tokens, axes, tooltips and base options.
 * Loaded before app.js (calculator, use cases) and frontier.js so every
 * chart in the app reads the same. */
function chartTheme() {
  const dk = matchMedia('(prefers-color-scheme:dark)').matches;
  const cssSans = getComputedStyle(document.documentElement).getPropertyValue('--sans').trim();
  return {
    dk,
    gc: dk ? 'rgba(255,255,255,.05)' : 'rgba(0,0,0,.04)',
    tc: dk ? 'rgba(255,255,255,.5)' : 'rgba(0,0,0,.4)',
    bg: dk ? '#1a1a18' : '#ffffff',
    border: dk ? 'rgba(255,255,255,.12)' : 'rgba(0,0,0,.1)',
    text: dk ? '#e4e4e0' : '#1a1a18',
    fontFamily: cssSans || "'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif",
  };
}

function escapeTooltipHtml(value) {
  return String(value ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function axisCommon(theme, title, formatter, extra = {}) {
  return {
    scale: true,
    name: title,
    nameLocation: 'middle',
    nameTextStyle: {
      color: theme.tc,
      fontFamily: theme.fontFamily,
      fontSize: 11,
    },
    splitLine: { lineStyle: { color: theme.gc } },
    axisLine: { lineStyle: { color: theme.gc } },
    axisTick: { lineStyle: { color: theme.gc } },
    axisLabel: {
      color: theme.tc,
      fontFamily: theme.fontFamily,
      fontSize: 10,
      formatter: value => formatter(Number(value)),
    },
    ...extra,
  };
}

function tooltipBase(theme, trigger, formatter) {
  const shadow = theme.dk ? 'rgba(0,0,0,.55)' : 'rgba(0,0,0,.14)';
  return {
    trigger,
    renderMode: 'html',
    backgroundColor: theme.bg,
    borderColor: theme.border,
    borderWidth: 1,
    padding: [9, 13],
    confine: true,
    extraCssText: `box-shadow:0 6px 24px ${shadow};border-radius:7px;font-family:${theme.fontFamily};line-height:1.35;max-width:min(460px,calc(100vw - 24px));white-space:normal;overflow-wrap:anywhere;`,
    textStyle: { color: theme.text, fontFamily: theme.fontFamily, fontSize: 11 },
    axisPointer: trigger === 'axis' ? {
      type: 'cross',
      snap: false,
      crossStyle: { color: theme.tc, opacity: 0.55, width: 1 },
      lineStyle: { color: theme.tc, opacity: 0.35, type: 'dashed', width: 1 },
      label: { show: false },
    } : undefined,
    formatter,
  };
}

function baseOption(theme, tooltipFormatter, trigger) {
  return {
    aria: { enabled: true, decal: { show: true } },
    animation: true,
    animationDuration: 280,
    animationEasing: 'cubicOut',
    textStyle: { fontFamily: theme.fontFamily },
    grid: { top: 18, right: 18, bottom: 48, left: 22, containLabel: true },
    legend: { show: false },
    tooltip: tooltipBase(theme, trigger || 'item', tooltipFormatter),
  };
}

function axisHeader(theme, label, value) {
  return `<div style="font-size:9px;color:${theme.tc};text-transform:uppercase;letter-spacing:.04em;margin-bottom:6px;padding-bottom:5px;border-bottom:1px solid ${theme.border};">${label}: <b style="color:${theme.text};">${value}</b></div>`;
}
