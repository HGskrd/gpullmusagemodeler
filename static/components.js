/* Component page. Loaded in <head>, before the app's own scripts, so that the
 * theme and the write block are in place when they run. */

/* Theme: the app only follows the system setting. Here ?theme= overrides it by
 * switching the dark media rules on or off, and matchMedia answers to match. */
(function () {
  const theme = new URLSearchParams(location.search).get('theme');
  if (theme !== 'light' && theme !== 'dark') return;
  document.documentElement.style.colorScheme = theme;
  for (const sheet of document.styleSheets) {
    for (const rule of sheet.cssRules) {
      if (rule instanceof CSSMediaRule && /prefers-color-scheme:\s*dark/.test(rule.media.mediaText)) {
        rule.media.mediaText = theme === 'dark' ? 'all' : 'not all';
      }
    }
  }
  const native = window.matchMedia.bind(window);
  window.matchMedia = query => (/prefers-color-scheme:\s*dark/.test(query)
    ? { matches: theme === 'dark', media: query, addEventListener() {}, removeEventListener() {} }
    : native(query));
})();

/* Shows hover, focus and pressed without a pointer: every app rule for a state gets
 * a twin for [data-state], so the samples can never drift from the real thing. */
(function () {
  const states = [[/:hover/g, 'hover'], [/:focus(-visible|-within)?/g, 'focus'], [/:active/g, 'active']];
  const twin = parent => {
    for (let i = parent.cssRules.length - 1; i >= 0; i--) {
      const rule = parent.cssRules[i];
      if (rule instanceof CSSMediaRule) twin(rule);
      if (!rule.selectorText) continue;
      const selector = states.reduce((text, [pseudo, name]) => text.replace(pseudo, `[data-state="${name}"]`), rule.selectorText);
      if (selector !== rule.selectorText) parent.insertRule(`${selector} { ${rule.style.cssText} }`, i + 1);
    }
  };
  for (const sheet of document.styleSheets) twin(sheet);
})();

/* Nothing on this page may change a scenario: reads pass (the pickers load
 * their real lists), every write stops here. */
const DEMO_NOTICE = 'Demo only: nothing was changed.';
const LOCAL_CONTROLS = '.seg, .seg-ctl, .pick, .qty, input, select';
function noticeBlocked(control) {
  if (!control.closest(LOCAL_CONTROLS)) showToast(DEMO_NOTICE, 'info');
}
document.addEventListener('htmx:configRequest', e => {
  if (e.detail.verb === 'get') return;
  e.preventDefault();
  noticeBlocked(e.detail.elt);
});
/* Most edits redraw #main-content. It does not exist here, so htmx stops earlier. */
document.addEventListener('htmx:targetError', e => noticeBlocked(e.detail.elt || e.target));
const nativeFetch = window.fetch.bind(window);
window.fetch = (url, options = {}) => ((options.method || 'GET').toUpperCase() === 'GET'
  ? nativeFetch(url, options)
  : Promise.reject(new Error(DEMO_NOTICE)));

/* The app re-renders a control from the server after each edit. Without that
 * round trip, show the new value here. */
document.addEventListener('click', e => {
  const demo = e.target.closest('.cx-demo');
  if (e.target.closest('.cx-demo a[href="#"]')) e.preventDefault();
  if (!demo) return;

  const button = e.target.closest('button');
  if (!button) return;
  const qty = button.closest('.qty');
  if (qty) {
    const input = qty.querySelector('input');
    input.value = Math.max(0, Number(input.value) + (button === qty.firstElementChild ? -1 : 1));
    return;
  }
  if (button.matches('.dc-chip, .wl-lock')) {
    button.setAttribute('aria-pressed', String(button.getAttribute('aria-pressed') !== 'true'));
    return;
  }
  const group = button.closest('.seg, .seg-ctl, .tabs');
  if (!group || group.closest('.picker')) return;
  group.querySelectorAll('button').forEach(item => {
    item.classList.remove('on');
    item.setAttribute('aria-pressed', String(item === button));
  });
});
document.addEventListener('change', e => {
  const label = e.target.closest('.cx-demo .pick')?.querySelector('.lbl');
  if (label) label.textContent = e.target.selectedOptions[0].text.split(' · ')[0];
  const chip = e.target.closest('.cx-demo .cap-chip');
  if (chip) chip.classList.toggle('on', e.target.checked);
});

/* WCAG contrast of two opaque colours, read back from a canvas pixel. */
function contrast(a, b) {
  const pen = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
  const light = color => {
    pen.fillStyle = color.trim();
    pen.fillRect(0, 0, 1, 1);
    const [r, g, blue] = [...pen.getImageData(0, 0, 1, 1).data].map(v => (v / 255 <= 0.03928 ? v / 3294.6 : ((v / 255 + 0.055) / 1.055) ** 2.4));
    return 0.2126 * r + 0.7152 * g + 0.0722 * blue;
  };
  const [high, low] = [light(a), light(b)].sort((x, y) => y - x);
  return (high + 0.05) / (low + 0.05);
}

/* "22px high · 10.5px Sans 500 · 6px corner", from the element as rendered. */
function measure(el) {
  const css = getComputedStyle(el);
  const text = getComputedStyle(el.querySelector('input, button:not([aria-label]), .lbl') || el);
  const family = text.fontFamily.includes('Mono') ? 'Mono' : 'Sans';
  const height = Math.round(el.getBoundingClientRect().height * 10) / 10;
  return [`${height}px high`, `${text.fontSize} ${family} ${text.fontWeight}`, `${css.borderTopLeftRadius} corner`].join(' · ');
}

/* How many of the app's own rules use a size, so the scale shows real use. */
async function countDeclarations(cells) {
  // From the files: browsers drop the size from a parsed `font: … var()` shorthand.
  const links = [...document.querySelectorAll('link[rel="stylesheet"]')]
    .filter(link => link.href.startsWith(location.origin) && !link.href.includes('/components.css'));
  const css = (await Promise.all(links.map(link => fetch(link.href).then(r => r.text())))).join('\n');
  const sizes = {};
  for (const [, size] of css.matchAll(/\bfont(?:-size)?:[^;}]*?([\d.]+px)/g)) sizes[size] = (sizes[size] || 0) + 1;
  cells.forEach(cell => { cell.textContent = `${sizes[cell.dataset.count.split(':')[1]] || 0}×`; });
}

function drawDemoChart() {
  const theme = chartTheme();
  const styles = getComputedStyle(document.documentElement);
  const line = (name, token, peak, type) => ({
    name, type: 'line', smooth: true, showSymbol: false,
    lineStyle: { width: 2, type }, color: styles.getPropertyValue(token).trim(),
    data: [1, 2, 4, 8, 16, 32, 64].map(users => [users, peak / (1 + users / 24)]),
  });
  const demo = echarts.init(document.getElementById('demoChart'));
  demo.setOption({
    ...baseOption(theme, points => axisHeader(theme, 'Users', points[0].value[0])
      + points.map(p => `${p.marker}${escapeTooltipHtml(p.seriesName)}: <b>${p.value[1].toFixed(0)}</b> tok/s`).join('<br>'), 'axis'),
    xAxis: axisCommon(theme, 'Concurrent users', String, { type: 'log', logBase: 2, nameGap: 28 }),
    yAxis: axisCommon(theme, 'tok/s per user', String, { type: 'value', nameGap: 36 }),
    series: [line('Config A', '--acc', 120, 'solid'), line('Config B', '--acc2', 90, 'dashed')],
  });
  window.addEventListener('resize', () => demo.resize());
}

document.addEventListener('DOMContentLoaded', () => {
  const styles = getComputedStyle(document.documentElement);
  document.querySelectorAll('[data-token]').forEach(el => {
    el.textContent = styles.getPropertyValue(el.dataset.token).trim();
  });
  document.querySelectorAll('[data-contrast]').forEach(el => {
    el.textContent = `${contrast(styles.getPropertyValue(el.dataset.contrast), styles.getPropertyValue('--bg0')).toFixed(1)}:1`;
  });
  // Heights are only right once Plex has replaced the fallback font.
  document.fonts.ready.then(() => document.querySelectorAll('[data-spec]').forEach(el => {
    el.textContent = measure(el.closest('.cx-item').querySelector(`.cx-demo ${el.dataset.spec}`));
  }));
  countDeclarations(document.querySelectorAll('[data-count]'));
  const theme = new URLSearchParams(location.search).get('theme') || 'system';
  document.querySelectorAll('[data-theme-choice]').forEach(button => {
    button.setAttribute('aria-pressed', String(button.dataset.themeChoice === theme));
    button.addEventListener('click', () => {
      const url = new URL(location.href);
      if (button.dataset.themeChoice === 'system') url.searchParams.delete('theme');
      else url.searchParams.set('theme', button.dataset.themeChoice);
      history.replaceState(null, '', url);
      location.reload();
    });
  });
  drawDemoChart();
});
