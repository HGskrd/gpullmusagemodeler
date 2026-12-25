/* Use-cases page: definition library load + import/export.
 * Shared wiring (tab id, headers, toasts, live sliders, HTMX listeners) lives in app.js. */
/* Every edit swaps the whole table, so what is open lives here, not in the DOM. */
const openUseCases = new Set();
const openReasons = new Set();

function showOpenRows() {
  document.querySelectorAll('[data-uc-row]').forEach(row => {
    const open = openUseCases.has(row.dataset.ucRow);
    const button = row.querySelector('.mr-more');
    row.classList.toggle('open', open);
    button.setAttribute('aria-expanded', String(open));
    button.textContent = open ? '▾' : '▸';
    document.getElementById(button.getAttribute('aria-controls')).hidden = !open;
  });
  document.querySelectorAll('[data-uc-why]').forEach(el => { el.open = openReasons.has(el.dataset.ucWhy); });
}

function openFromHash() {
  const row = document.getElementById(decodeURIComponent(location.hash.slice(1)));
  if (!row?.dataset.ucRow) return;
  openUseCases.add(row.dataset.ucRow);
  showOpenRows();
  row.scrollIntoView();
}

function replaceLibrary(html) {
  const target = document.getElementById('useCaseLibrary');
  if (!target) return;
  target.innerHTML = html;
  if (window.htmx) htmx.process(target);
  bindLiveSliders(target);
  showOpenRows();
}

function exportUseCaseLibrary() {
  fetch('/use-cases/export', { headers: requestHeaders() })
    .then(async r => {
      if (r.ok) return r.blob();
      let message = await r.text();
      try {
        const data = JSON.parse(message);
        if (data && data.error) message = data.error;
      } catch {}
      throw new Error(message || `Export failed (${r.status})`);
    })
    .then(blob => {
      const objectUrl = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = objectUrl;
      a.download = 'use-case-library.json';
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(objectUrl);
    })
    .catch(err => showToast(err.message));
}

function importUseCaseLibrary(input) {
  const file = input && input.files && input.files[0];
  if (!file) return;
  file.text()
    .then(text => postPartial('/use-cases/import', new URLSearchParams({ json: text }).toString()))
    .then(replaceLibrary)
    .catch(err => showToast(err.message))
    .finally(() => { input.value = ''; });
}

document.addEventListener('DOMContentLoaded', () => {
  fetch('/use-cases/library', { headers: requestHeaders({ 'HX-Request': 'true' }) })
    .then(r => r.text())
    .then(replaceLibrary)
    .then(openFromHash)
    .catch(console.error);
});

document.addEventListener('click', e => {
  const row = e.target.closest('[data-uc-row]');
  if (!row || String(window.getSelection())) return;
  const key = row.dataset.ucRow;
  if (!openUseCases.delete(key)) openUseCases.add(key);
  showOpenRows();
});
document.addEventListener('toggle', e => {
  const key = e.target.dataset?.ucWhy;
  if (!key || !e.target.isConnected) return;
  if (e.target.open) openReasons.add(key); else openReasons.delete(key);
}, true);
window.addEventListener('hashchange', openFromHash);

/* Rows arrive closed, so HTMX cannot refocus a field inside one. Remember it here:
 * tabbing to the next field must survive the save of the previous one. */
let editedField = null;
document.addEventListener('htmx:beforeSwap', e => {
  if (e.detail.target?.id !== 'useCaseLibrary') return;
  const field = document.activeElement;
  editedField = field && e.detail.target.contains(field) ? field.id : null;
});

/* A new definition opens straight away, ready to be named. */
document.addEventListener('htmx:afterSwap', e => {
  if (e.detail.target?.id !== 'useCaseLibrary') return;
  const added = e.detail.pathInfo?.requestPath === '/use-cases/definition/add';
  const key = added ? [...document.querySelectorAll('[data-uc-row]')].at(-1)?.dataset.ucRow : null;
  if (key) openUseCases.add(key);
  showOpenRows();
  if (key) { document.getElementById(`def-name-${key}`)?.select(); return; }
  const field = editedField && document.getElementById(editedField);
  if (!field) return;
  field.focus({preventScroll: true});
  if (field.type === 'text') field.select();
});
