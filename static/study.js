// The economic tabs are replaced on every planner edit. Bind each result to
// its exact panel node so a slow request can never overwrite newer settings.
(() => {
  const selector = '.alternatives[data-config]';
  const results = new WeakMap();
  const running = new WeakMap();

  function download(value, name) {
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], {type:'application/json'}));
    link.download = name + '.json';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }

  async function compare(panel, saved) {
    running.get(panel)?.abort();
    const controller = new AbortController();
    running.set(panel, controller);
    const status = panel.querySelector('[role=status]');
    const output = panel.querySelector('.alt-output');
    const retry = panel.querySelector('.alt-tools [data-action=retry]');
    const save = panel.querySelector('[data-action=save]');
    retry.hidden = save.hidden = true;
    const prepared = !saved && panel.hasAttribute('data-prepared');
    if (!prepared) {
      panel.removeAttribute('data-prepared');
      output.replaceChildren();
    }
    results.delete(panel);
    status.textContent = prepared ? 'Preparing export…' : 'Comparing model assignments and GPU counts…';
    try {
      // Match the quick planner's full-capacity assumption. No second set
      // of user inputs or hidden headroom adjustment.
      const settings = saved ? {...saved.options, archive:saved.scenario}
        : {panel:panel.dataset.config, search:true, util:1};
      async function load(first) {
        const headers = requestHeaders({'Content-Type':'application/json'});
        if (first) headers['X-Study-First'] = '1';
        const response = await fetch('/econ/study', {
          method:'POST', headers, body:JSON.stringify(settings), signal:controller.signal
        });
        const data = await response.json();
        if (!response.ok) throw Error(data.error || 'Comparison unavailable.');
        return data;
      }
      const current = () => running.get(panel) === controller && panel.isConnected;
      let data = await load(!saved);
      if (!current()) return;
      if (data.partial) {
        output.innerHTML = data.html;
        status.textContent = 'Checking remaining alternatives…';
        data = await load(false);
        if (!current()) return;
      }
      const {html, result} = data;
      const expanded = [...output.querySelectorAll('.alt-row[open] .alt-name')].map(n => n.title);
      output.innerHTML = html;
      output.querySelectorAll('.alt-name').forEach(n => {
        if (expanded.includes(n.title)) n.closest('details').open = true;
      });
      if (saved) {
        const old = saved.current;
        const now = result.current;
        const changes = ['engine','catalog','pricing'].filter(k =>
          JSON.stringify(result.history[k]) !== JSON.stringify(saved.history[k]));
        output.querySelector('.alt-archive span').textContent =
          'Saved setup · ' + (old.coverage*100).toFixed(1) + '% → ' + (now.coverage*100).toFixed(1) +
          '% local · $/day ' + (old.cost?.toFixed(2) ?? '—') + ' → ' + (now.cost?.toFixed(2) ?? '—') +
          (changes.length ? ' · Changed ' + changes.join(', ') : '');
      }
      results.set(panel, result);
      status.textContent = '';
      save.hidden = false;
    } catch (error) {
      if (controller.signal.aborted) return;
      status.textContent = error.message;
      retry.hidden = false;
    } finally {
      if (running.get(panel) === controller) running.delete(panel);
    }
  }

  // Prepare the exact comparison during idle time. Never queue a backlog
  // of obsolete searches while the user is dragging sliders.
  const warming = new Set();
  let timer;
  function schedule() {
    clearTimeout(timer);
    timer = setTimeout(() => {
      if (document.hidden || navigator.connection?.saveData ||
          !document.querySelector('#main-content:not([inert])')) return;
      for (const panel of document.querySelectorAll(selector)) {
        const id = panel.dataset.config;
        if (panel.hasAttribute('data-prepared') || warming.has(id) ||
            running.has(panel) || results.has(panel)) continue;
        warming.add(id);
        compare(panel).finally(() => {
          warming.delete(id);
          if (!panel.isConnected) schedule();
        });
      }
    }, 500);
  }
  for (const event of ['refreshChart', 'htmx:afterSwap', 'htmx:oobAfterSwap']) {
    document.body.addEventListener(event, schedule);
  }
  document.addEventListener('visibilitychange', schedule);
  document.addEventListener('DOMContentLoaded', schedule);

  // If opened before preparation finishes, reuse the in-flight comparison.
  const observer = new IntersectionObserver(entries => {
    for (const {target, isIntersecting} of entries) {
      if (!isIntersecting) continue;
      observer.unobserve(target);
      if (target.isConnected && !results.has(target) && !running.has(target)) compare(target);
    }
  });
  document.addEventListener('alternatives-visible', event => {
    if (!event.target.hasAttribute('data-prepared')) observer.observe(event.target);
  });
  document.addEventListener('click', async event => {
    const button = event.target.closest('button');
    const panel = button?.closest(selector);
    if (!panel) return;
    const {action, plan} = button.dataset;
    if (action === 'retry') return compare(panel);
    if (action === 'load') return panel.querySelector('input[type=file]').click();
    if (panel.hasAttribute('data-prepared') && !results.has(panel)) {
      if (running.has(panel)) return;
      await compare(panel);
      if (!panel.isConnected) return;
    }
    const result = results.get(panel);
    if (!result) return;
    if (action === 'save') download(result, 'planning-study');
    if (action === 'probes') download(result.current.probes, 'planner-probes');
    if (plan !== undefined) {
      const chosen = result.plans[Number(plan)];
      const scenario = structuredClone(result.scenario);
      scenario.panel_a.gpus = chosen.fleet;
      scenario.panel_a.models = chosen.allocation.map(({hardware,...am}) => am);
      scenario.panel_a.auto_mode = false;
      if (result.options.offline) scenario.panel_a.cloud_enabled = false;
      download(scenario, 'candidate-' + plan);
    }
  });
  document.addEventListener('change', async event => {
    const input = event.target;
    const panel = input.closest(selector);
    if (!panel || !input.files?.length) return;
    try {
      const saved = JSON.parse(await input.files[0].text());
      if (!saved.current || !saved.options || !saved.scenario?.panel_a || !saved.history) {
        throw Error('Choose a saved comparison.');
      }
      await compare(panel, saved);
    } catch (error) {
      panel.querySelector('[role=status]').textContent = error.message;
    } finally { input.value = ''; }
  });
})();
