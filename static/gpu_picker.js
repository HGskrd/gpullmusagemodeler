function normalizedPickerGpuCount(trigger) {
  let count = Number(window.selectedGpuCount ?? 8) || 8;
  if (trigger?.dataset?.systemGpus) count *= Number(trigger.dataset.systemGpus);
  const minCount = Number(trigger?.dataset?.minCount ?? 1) || 1;
  const multiple = Number(trigger?.dataset?.countMultiple ?? 1) || 1;
  count = Math.max(count, minCount);
  if (multiple > 1) count = Math.ceil(count / multiple) * multiple;
  return count;
}

/* Vendor and quantity are remembered while the user adds pools. */
window.selectedGpuCount = 8;
const gpuPickerCounts = { Apple: 1, Tinygrad: 1 };
let gpuPickerVendor = 'NVIDIA';
function syncGpuCountSelector(root) {
  if (!root?.querySelector('[data-gpu-picker]')) return;
  const count = gpuPickerCounts[gpuPickerVendor] ?? 8;
  window.selectedGpuCount = count;
  root.querySelector('[data-gpu-quantity-label]').textContent = gpuPickerVendor === 'Tinygrad' ? 'Systems' : 'Quantity';
  root.querySelectorAll('[data-gcnt]').forEach(button => {
    const selected = Number(button.dataset.gcnt) === count;
    button.classList.toggle('selected', selected);
    button.setAttribute('aria-pressed', String(selected));
  });
  root.querySelectorAll('[data-gpu-key]').forEach(button => {
    const actual = normalizedPickerGpuCount(button);
    const units = button.dataset.systemGpus ? `${count} systems (${actual} GPUs)` : `${actual} GPUs`;
    button.title = `Add ${units} · ${button.dataset.gpuName}. ${button.dataset.hardwareDetail}`;
  });
}
function filterGpuPicker(root, allowSwitch = false) {
  const query = root.querySelector('[data-hardware-search]').value.trim().toLocaleLowerCase();
  const words = query.split(/\s+/).filter(Boolean);
  const matches = new Map();
  root.querySelectorAll('[data-gpu-vendor-panel]').forEach(panel => {
    let total = 0;
    panel.querySelectorAll('.gpu-picker-family').forEach(family => {
      let visible = 0;
      family.querySelectorAll('[data-gpu-key]').forEach(button => {
        const match = words.every(word => button.dataset.hardwareMatch.toLocaleLowerCase().includes(word));
        button.hidden = !match;
        if (match) visible++;
      });
      family.hidden = visible === 0;
      total += visible;
    });
    const custom = panel.querySelector('[data-tinybox-configurator]');
    if (custom) {
      const configs = JSON.parse(custom.dataset.tinyboxConfigs);
      const match = configs.some(config => words.every(word =>
        `Tinygrad ${config.name} ${config.gpu} ${config.details}`.toLocaleLowerCase().includes(word)));
      custom.hidden = !match;
      if (match) total++;
    }
    matches.set(panel.dataset.gpuVendorPanel, total);
  });
  if (allowSwitch && !matches.get(gpuPickerVendor)) {
    const first = [...matches].find(([, count]) => count > 0);
    if (first) gpuPickerVendor = first[0];
  }
  root.querySelectorAll('[data-gpu-vendor]').forEach(button => {
    const selected = button.dataset.gpuVendor === gpuPickerVendor;
    button.classList.toggle('acc', selected);
    button.setAttribute('aria-selected', String(selected));
    button.tabIndex = selected ? 0 : -1;
  });
  root.querySelectorAll('[data-gpu-vendor-panel]').forEach(panel => {
    panel.hidden = panel.dataset.gpuVendorPanel !== gpuPickerVendor;
  });
  root.querySelector('[data-hardware-empty]').hidden = !!matches.get(gpuPickerVendor);
  syncGpuCountSelector(root);
}
function initGpuPicker(root) {
  if (!root.querySelector('[data-gpu-picker]')) return;
  initTinyboxPicker(root);
  filterGpuPicker(root);
  root.querySelector('[data-hardware-search]').addEventListener('input', () => filterGpuPicker(root, true));
  root.addEventListener('click', event => {
    const vendor = event.target.closest('[data-gpu-vendor]');
    const quantity = event.target.closest('[data-gcnt]');
    if (vendor) {
      gpuPickerVendor = vendor.dataset.gpuVendor;
      filterGpuPicker(root);
    } else if (quantity) {
      gpuPickerCounts[gpuPickerVendor] = Number(quantity.dataset.gcnt);
      syncGpuCountSelector(root);
    }
  });
  root.addEventListener('keydown', event => {
    const vendor = event.target.closest('[data-gpu-vendor]');
    if (event.key === 'Escape') {
      const trigger = root.parentElement.querySelector('[data-picker]');
      closePicker();
      trigger?.focus();
    } else if (vendor && ['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) {
      event.preventDefault();
      const tabs = [...root.querySelectorAll('[data-gpu-vendor]')];
      const offset = event.key === 'ArrowRight' ? 1 : -1;
      const index = event.key === 'Home' ? 0 : event.key === 'End' ? tabs.length - 1 : (tabs.indexOf(vendor) + offset + tabs.length) % tabs.length;
      tabs[index].click();
      tabs[index].focus();
    }
  });
}

function initTinyboxPicker(root) {
  const form = root.querySelector('[data-tinybox-configurator]');
  if (!form) return;
  const configs = JSON.parse(form.dataset.tinyboxConfigs);
  const controls = [...form.querySelectorAll('[data-tinybox-field]')];
  const field = name => controls.find(control => control.dataset.tinyboxField === name);
  const update = changed => {
    const platform = field('platform').value;
    if (!['32', platform === 'G4' ? '128' : '192'].includes(field('memory').value)) field('memory').value = '32';
    if (changed === 'platform' && platform === 'G4' && field('storage').value === 'RAID4X4') field('storage').value = 'BOOT';
    if (changed === 'power' && field('power').value === '1700' && ['6X9070XT', '14XR9700'].includes(field('gpu').value)) field('gpu').value = 'NONE';
    const selection = Object.fromEntries(controls.map(control => [control.dataset.tinyboxField, control.value]));
    controls.forEach(control => {
      const name = control.dataset.tinyboxField;
      [...control.options].forEach(option => {
        option.disabled = !['platform', 'power'].includes(name) && !configs.some(config =>
          config[name] === option.value && controls.every(other => {
            const otherName = other.dataset.tinyboxField;
            return otherName === name || config[otherName] === selection[otherName];
          }));
      });
    });
    const config = configs.find(config => controls.every(control =>
      config[control.dataset.tinyboxField] === control.value));
    const button = form.querySelector('[data-tinybox-add]');
    button.disabled = !config?.count;
    if (config) {
      const ram = config.count * (config.gpu.includes('9070XT') ? 16 : 32);
      form.querySelector('[data-tinybox-summary]').textContent = `$${config.price.toLocaleString('en-US')} / system · ${config.count} GPUs · ${ram} GB GPU RAM · ${config.count * 640} GB/s aggregate. ${config.count ? '' : 'Select GPUs to add this system.'}`;
      Object.assign(button.dataset, {
        gpuKey: config.key, gpuName: config.name, systemGpus: String(config.count),
        minCount: String(config.count), countMultiple: String(config.count),
        hardwareDetail: config.details,
      });
      button.textContent = config.count ? 'Add configured system' : 'No GPUs selected';
    }
    syncGpuCountSelector(root);
  };
  form.addEventListener('change', event => update(event.target.dataset.tinyboxField));
  update();
}
