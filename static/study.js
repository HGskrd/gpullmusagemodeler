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
    output.replaceChildren();
    results.delete(panel);
    status.textContent = 'Comparing model assignments and GPU counts…';
    try {
      // Match the quick planner's full-capacity assumption. No second set
      // of user inputs or hidden headroom adjustment.
      const settings = saved ? {...saved.options, archive:saved.scenario}
        : {panel:panel.dataset.config, search:true, util:1};
      const response = await fetch('/econ/study', {
        method:'POST', headers:requestHeaders({'Content-Type':'application/json'}),
        body:JSON.stringify(settings), signal:controller.signal
      });
      const {html, result, error} = await response.json();
      if (running.get(panel) !== controller || !panel.isConnected) return;
      if (!response.ok) throw Error(error || 'Comparison unavailable.');
      output.innerHTML = html;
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

  // Observe only the selected tab, including after out-of-band updates.
  const observer = new IntersectionObserver(entries => {
    for (const {target, isIntersecting} of entries) {
      if (!isIntersecting) continue;
      observer.unobserve(target);
      if (target.isConnected && !results.has(target) && !running.has(target)) compare(target);
    }
  });
  document.addEventListener('alternatives-visible', event => observer.observe(event.target));
  document.addEventListener('click', event => {
    const button = event.target.closest('button');
    const panel = button?.closest(selector);
    if (!panel) return;
    const {action, plan} = button.dataset;
    if (action === 'retry') return compare(panel);
    if (action === 'load') return panel.querySelector('input[type=file]').click();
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
