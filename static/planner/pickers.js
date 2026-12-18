/* Picker toggle (only JS needed for dropdowns) */
let openPicker = null;
function closePicker() {
  if (!openPicker) return;
  const trigger = openPicker.parentElement?.querySelector('[data-picker]');
  if (trigger) trigger.setAttribute('aria-expanded', 'false');
  openPicker.remove();
  openPicker = null;
}
document.addEventListener('click', e => {
  if (!e.target.closest('.picker') && !e.target.closest('[data-picker]')) closePicker();
});

function positionPicker(picker) {
  if (!picker?.isConnected) return;
  picker.style.transform = '';
  const bounds = picker.getBoundingClientRect();
  const shift = Math.max(12 - bounds.left, Math.min(0, window.innerWidth - 12 - bounds.right));
  picker.style.transform = `translateX(${shift}px)`;
}

function togglePicker(btn, url) {
  const wrap = btn.closest('.picker-wrap');
  const shouldCloseOnly = openPicker && openPicker.parentElement === wrap;
  closePicker();
  if (shouldCloseOnly) return;
  const pk = document.createElement('div');
  pk.className = 'picker';
  pk.innerHTML = '<div style="padding:10px;text-align:center;" class="T">Loading...</div>';
  wrap.appendChild(pk);
  positionPicker(pk);
  openPicker = pk;
  btn.setAttribute('aria-expanded', 'true');
  pk.setAttribute('role', 'dialog');
  pk.setAttribute('aria-label', `${btn.textContent.trim()} options`);
  fetch(withTabUrl(url), { headers: requestHeaders() }).then(r => r.text()).then(html => {
    replaceHtml(pk, html);
    initGpuPicker(pk);
    initModelPicker(pk);
    positionPicker(pk);
  });
}

function postPartial(url, body) {
  chartRequestEpoch++;
  return fetch(url, {
    method: 'POST',
    headers: requestHeaders({
      'Content-Type': 'application/x-www-form-urlencoded',
      'HX-Request': 'true',
    }),
    body: body || '',
  }).then(async r => {
    const text = await r.text();
    if (r.ok) return text;
    let message = text || `Request failed (${r.status})`;
    try {
      const data = JSON.parse(text);
      if (data && data.error) message = data.error;
    } catch {}
    throw new Error(message);
  });
}

function addGpuFromPicker(panel, gpuType, trigger) {
  const count = normalizedPickerGpuCount(trigger);
  const body = `panel=${encodeURIComponent(panel)}&gpu_type=${encodeURIComponent(gpuType)}&count=${encodeURIComponent(count)}`;
  postPartial('/gpu/add', body)
    .then(html => {
      replaceHtml(document.getElementById('main-content'), html);
      closePicker();
      document.body.dispatchEvent(new Event('refreshChart'));
    })
    .catch(err => showToast(err.message));
}

/* Model picker: rows carry server-computed fit/quality flags (data-pass-*).
   JS only searches, dims rows failing an active filter, and sorts passing rows
   first. Query and chip state persist across kind-tab swaps. */
let modelPickerQuery = '';
// null = not chosen yet: take the server's default (fit filter on only when
// some GPUs are free), then keep the viewer's choice across tab swaps.
const modelPickerFilters = { fit: null, quality: null, published: null };
function filterModelPicker(root) {
  const list = root.querySelector('[data-model-list]');
  if (!list) return;
  root.querySelectorAll('[data-model-filter]').forEach(chip => {
    if (modelPickerFilters[chip.dataset.modelFilter] === null) {
      modelPickerFilters[chip.dataset.modelFilter] = chip.getAttribute('aria-pressed') === 'true';
    }
  });
  const words = modelPickerQuery.trim().toLocaleLowerCase().split(/\s+/).filter(Boolean);
  const active = [...root.querySelectorAll('[data-model-filter]')]
    .filter(chip => !chip.disabled && modelPickerFilters[chip.dataset.modelFilter])
    .map(chip => chip.dataset.modelFilter);
  root.querySelectorAll('[data-model-filter]').forEach(chip => {
    chip.setAttribute('aria-pressed', String(!chip.disabled && !!modelPickerFilters[chip.dataset.modelFilter]));
  });
  const passes = row => active.every(name => row.dataset[`pass${name[0].toUpperCase()}${name.slice(1)}`] === '1');
  const order = rows => rows
    .map((row, index) => ({ row, index, pass: passes(row) }))
    .sort((a, b) => (b.pass - a.pass) || (a.index - b.index));
  const groups = root._modelGroups;
  let visible = 0;
  const place = (container, entries) => entries.forEach(({ row, pass }) => {
    const match = words.every(word => row.dataset.modelMatch.includes(word));
    const entry = row.closest('.model-picker-entry');
    entry.hidden = !match;
    row.classList.toggle('dim', !pass);
    if (match) visible++;
    container.appendChild(entry);
  });
  if (words.length) {
    // Searching: one flat list, passing rows first, catalog order otherwise.
    groups.forEach(group => { group.el.hidden = true; });
    place(list, order(groups.flatMap(group => group.rows)));
  } else {
    groups.forEach(group => {
      list.appendChild(group.el);
      place(group.el, order(group.rows));
      group.el.hidden = !group.rows.length;
    });
  }
  root.querySelector('[data-model-empty]').hidden = visible > 0;
}
function firstPassingModelRow(root) {
  return [...root.querySelectorAll('[data-model-list] [data-model-row]')]
    .find(row => !row.closest('[hidden]') && !row.classList.contains('dim'));
}
function initModelPicker(root) {
  const head = root?.querySelector('[data-model-picker]');
  if (!head) return;
  root._modelGroups = [...root.querySelectorAll('[data-model-group]')].map(el => ({
    el,
    rows: [...el.querySelectorAll('[data-model-row]')],
  }));
  root.querySelectorAll('[data-show-weights]').forEach(row => {
    row.addEventListener('click', () => row.closest('.model-picker-entry').querySelector('summary').click());
  });
  const search = head.querySelector('[data-model-search]');
  search.value = modelPickerQuery;
  root.style.setProperty('--model-picker-head', `${head.offsetHeight}px`);
  filterModelPicker(root);
  search.addEventListener('input', () => {
    modelPickerQuery = search.value;
    filterModelPicker(root);
  });
  head.addEventListener('click', event => {
    const chip = event.target.closest('[data-model-filter]');
    if (!chip || chip.disabled) return;
    modelPickerFilters[chip.dataset.modelFilter] = !modelPickerFilters[chip.dataset.modelFilter];
    filterModelPicker(root);
  });
  search.addEventListener('keydown', event => {
    if (event.key !== 'Enter') return;
    event.preventDefault();
    firstPassingModelRow(root)?.click();
  });
  if (!root._modelPickerEscape) {
    // The .picker element survives kind-tab swaps; bind Escape once.
    root._modelPickerEscape = true;
    root.addEventListener('keydown', event => {
      if (event.key !== 'Escape') return;
      const trigger = root.parentElement?.querySelector('[data-picker]');
      closePicker();
      trigger?.focus();
    });
  }
  search.focus({ preventScroll: true });
}
document.body.addEventListener('htmx:afterSwap', e => {
  if (e.detail.target?.classList?.contains('picker')) initModelPicker(e.detail.target);
});
