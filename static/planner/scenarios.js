function exportUseCases(panel) {
  const url = withTabUrl(`/project/export?panel=${encodeURIComponent(panel)}`);
  fetch(url, { headers: requestHeaders() })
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
      a.download = `use-cases-${panel.toLowerCase()}.json`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(objectUrl);
    })
    .catch(err => showToast(err.message));
}

function importUseCases(panel, input) {
  const file = input && input.files && input.files[0];
  if (!file) return;
  file.text()
    .then(text => {
      const body = new URLSearchParams({ panel, json: text }).toString();
      return postPartial('/project/import', body);
    })
    .then(html => {
      replaceHtml(document.getElementById('main-content'), html);
      document.body.dispatchEvent(new Event('refreshChart'));
    })
    .catch(err => showToast(err.message))
    .finally(() => { input.value = ''; });
}

function exportScenario() {
  fetch(withTabUrl('/scenario/export'), { headers: requestHeaders() })
    .then(async response => {
      if (response.ok) return response.blob();
      const data = await response.json().catch(() => ({}));
      throw new Error(data.error || `Export failed (${response.status})`);
    })
    .then(blob => {
      const objectUrl = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = objectUrl;
      link.download = 'gpu-llm-scenario.json';
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(objectUrl);
      showToast('Scenario exported.', 'info');
    })
    .catch(error => showToast(error.message || 'Could not export scenario.'));
}

function importScenario(input) {
  const file = input?.files?.[0];
  if (!file) return;
  file.text()
    .then(json => postPartial('/scenario/import', new URLSearchParams({ json }).toString()))
    .then(html => {
      replaceHtml(document.getElementById('main-content'), html);
      document.body.dispatchEvent(new Event('refreshChart'));
      showToast('Scenario imported.', 'info');
      document.getElementById('main-content')?.focus();
    })
    .catch(error => showToast(error.message || 'Could not import scenario.'))
    .finally(() => { input.value = ''; });
}

function writeClipboardText(text) {
  const fallback = () => {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.position = 'fixed';
    ta.style.left = '-9999px';
    ta.style.top = '0';
    document.body.appendChild(ta);
    ta.select();
    try {
      const ok = document.execCommand('copy');
      if (!ok) throw new Error('Copy command failed');
      return Promise.resolve();
    } catch (err) {
      return Promise.reject(err);
    } finally {
      ta.remove();
    }
  };
  if (navigator.clipboard && window.isSecureContext) {
    return navigator.clipboard.writeText(text).catch(fallback);
  }
  return fallback();
}

function copyProjectionReport(button) {
  const original = button ? button.textContent : '';
  if (button) {
    button.disabled = true;
    button.textContent = 'Copying...';
  }
  fetch(withTabUrl('/api/projection-report'), { headers: requestHeaders() })
    .then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(data.error || `Report failed (${r.status})`);
      return data.text || '';
    })
    .then(text => writeClipboardText(text))
    .then(() => {
      if (button) button.textContent = 'Copied';
      showToast('Report copied to clipboard.', 'info');
    })
    .catch(err => showToast(err.message || 'Could not copy report.'))
    .finally(() => {
      setTimeout(() => {
        if (!button) return;
        button.disabled = false;
        button.textContent = original || 'Copy report';
      }, 900);
    });
}

function deleteStoredScenarios(button) {
  const original = button?.textContent || 'Delete my stored scenarios';
  if (button) { button.disabled = true; button.textContent = 'Deleting...'; }
  fetch(withTabUrl('/session/data'), {
    method: 'DELETE',
    headers: requestHeaders({ 'Accept': 'application/json' }),
  }).then(async response => {
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || `Delete failed (${response.status})`);
    try { window.sessionStorage.removeItem(TAB_STORAGE_KEY); } catch {}
    showToast(data.message || 'Stored scenarios deleted. Reloading a fresh example.', 'info');
    setTimeout(() => window.location.assign('/'), 650);
  }).catch(error => {
    showToast(error.message || 'Could not delete stored scenarios.');
    if (button) { button.disabled = false; button.textContent = original; }
  });
}
