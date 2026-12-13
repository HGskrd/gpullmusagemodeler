/* Shared final-plan views for Overview, Journeys and Demand. */
window.Insights = (() => {
  const { A, esc, fmt, pct, shortGpu, shortModel, ago, countryName } = UI;
  const el = (id) => document.getElementById(id);
  const fraction = (n, d) => d ? pct(n / d) : "—";
  const plural = (n, one, many) => fmt(n) + " " + (n === 1 ? one : many);
  const outcome = (fit) => fit == null ? "unknown" : fit ? "yes" : "no";
  const mode = (id) => el(id)?.querySelector('[aria-pressed="true"]').dataset.mode;
  const pairKey = (p) => JSON.stringify([p.model, p.gpu]);
  let selected = null;

  function controls(render) {
    document.querySelectorAll("#measure button, #outcomes button").forEach((button) => {
      button.onclick = () => {
        for (const other of button.parentElement.children) other.setAttribute("aria-pressed", other === button);
        render();
      };
    });
    document.querySelectorAll("[data-series]").forEach((button) => {
      button.onclick = () => {
        button.setAttribute("aria-pressed", button.getAttribute("aria-pressed") !== "true");
        const line = el("series-" + button.dataset.series);
        if (line) line.style.display = button.getAttribute("aria-pressed") === "true" ? "" : "none";
      };
    });
  }

  function placements(visitors) {
    const rows = [];
    for (const v of visitors) for (const s of v.sessions) {
      for (const m of s.final?.models || []) {
        if (m.gpu) rows.push({ v, model: m.key, gpu: m.gpu, qty: m.qty, prec: m.prec, fits: m.fits });
      }
    }
    return rows;
  }

  // Reach counts a visitor once. Rates count placements and omit indeterminate outcomes.
  function groups(rows, key) {
    const map = new Map();
    for (const row of rows) {
      const k = key(row);
      if (!map.has(k)) map.set(k, { key: k, ids: new Set(), yes: 0, no: 0, unknown: 0 });
      const group = map.get(k);
      group.ids.add(row.v.id);
      group[outcome(row.fits)]++;
    }
    return map;
  }

  function top(rows, field, limit) {
    return [...groups(rows, (p) => p[field]).values()]
      .sort((a, b) => b.ids.size - a.ids.size).slice(0, limit);
  }

  function table(headers, rows, empty) {
    if (!rows.length) return `<p class="T">${empty}</p>`;
    return `<table class="dc-read"><thead><tr>${headers.map((h) => `<th>${h}</th>`).join("")}</tr></thead>
      <tbody>${rows.map((r) => `<tr>${r.map((v) => `<td>${v}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  }

  function rank(rows, field, label) {
    const data = top(rows, field, 6).map(({ key, ids, yes, no }) => {
      const rate = fraction(yes, yes + no);
      const bar = yes + no ? `<span class="fit-bar"><i style="width:${rate}"></i></span>` : "";
      return [esc(label(key)), fmt(ids.size), fmt(yes), fmt(no), bar + rate];
    });
    return table([field === "gpu" ? "GPU" : "Model", "Visitors", "Fit", "No fit", "Fit rate"], data, "No placements in this range.");
  }

  function failures(visitors) {
    const rows = [...groups(placements(visitors), pairKey).values()]
      .filter((g) => g.no).sort((a, b) => b.no - a.no).slice(0, 8)
      .map(({ key, ids, yes, no }) => {
        const [model, gpu] = JSON.parse(key);
        return [esc(shortModel(model)), esc(shortGpu(gpu)), fmt(ids.size), fmt(no), fraction(yes, yes + no)];
      });
    el("failures").innerHTML = table(["Model", "GPU", "Visitors", "No fit", "Fit rate"], rows, "No failed placements in this range.");
  }

  function recent(visitors, limit) {
    const filter = mode("outcomes") || "all";
    const sessions = [];
    for (const v of visitors) for (const s of v.sessions) {
      if (!s.final?.models.length || (filter !== "all" && outcome(s.final.fit) !== filter)) continue;
      sessions.push({ v, s });
    }
    const rows = sessions.sort((a, b) => b.s.end - a.s.end).slice(0, limit).map(({ v, s }) => {
      const state = outcome(s.final.fit);
      const status = { yes: "Fits", no: "Doesn’t fit", unknown: "Unknown" }[state];
      const url = el("content").dataset.people + "#v=" + encodeURIComponent(v.id);
      return [`<a href="${esc(url)}">${esc(v.city || countryName(v.country))}</a>`,
        esc(s.final.models.map((m) => shortModel(m.key)).join(", ")),
        esc(s.final.gpus.map((g) => fmt(g.qty) + "× " + shortGpu(g.key)).join(" + ") || "—"),
        fmt(v.sessions.length), `<span class="fit-${state}">${status}</span>`, ago(s.end)];
    });
    el("recent").innerHTML = table(["Location", "Model", "Hardware", "Visits", "Outcome", "Last seen"], rows, "No matching configurations in this range.");
  }

  function matrix(rows) {
    const grid = el("pair-grid"), detail = el("pair-detail");
    const cells = groups(rows, pairKey);
    const models = top(rows, "model", 8), gpus = top(rows, "gpu", 8);
    const visible = models.flatMap((m) => gpus.map((g) => cells.get(JSON.stringify([m.key, g.key]))));
    const max = Math.max(1, ...visible.map((g) => g?.ids.size || 0));
    const byFit = mode("measure") === "fit";
    grid.replaceChildren();
    detail.textContent = "";
    if (!visible.some(Boolean)) {
      grid.textContent = rows.length ? "No pairings among the most popular models and GPUs." : "No model placements in this range.";
      selected = null;
      return;
    }
    grid.style.gridTemplateColumns = `minmax(150px, 1.5fr) repeat(${gpus.length}, minmax(94px, 1fr))`;
    grid.innerHTML = "<span></span>" + gpus.map((g) => `<span>${esc(shortGpu(g.key))}</span>`).join("");
    function select(group) {
      selected = group.key;
      const [m, g] = JSON.parse(selected);
      for (const b of grid.querySelectorAll("button")) b.setAttribute("aria-pressed", b.dataset.key === selected);
      detail.textContent = [shortModel(m) + " × " + shortGpu(g), plural(group.ids.size, "visitor", "visitors"),
        fmt(group.yes) + " fit", fmt(group.no) + " failed", fmt(group.unknown) + " unknown",
        fraction(group.yes, group.yes + group.no) + " fit rate"].join(" · ");
    }
    visible.forEach((group, i) => {
      const m = models[Math.floor(i / gpus.length)], g = gpus[i % gpus.length];
      if (i % gpus.length === 0) {
        const label = document.createElement("span");
        label.className = "model-label";
        label.textContent = shortModel(m.key);
        grid.append(label);
      }
      if (!group) {
        grid.append(document.createElement("span"));
        return;
      }
      const b = document.createElement("button");
      const known = group.yes + group.no;
      const intensity = byFit ? group.yes / (known || 1) : group.ids.size / max;
      b.type = "button";
      b.textContent = byFit ? fraction(group.yes, known) : fmt(group.ids.size);
      b.dataset.key = group.key;
      b.setAttribute("aria-label", `${shortModel(m.key)} on ${shortGpu(g.key)} · ${b.textContent}`);
      b.style.background = `color-mix(in srgb, var(--${byFit ? "good" : "accent"}) ${intensity > 0.62 ? 88 + 12 * intensity : 6 + 56 * intensity}%, var(--bg))`;
      if (intensity > 0.62) b.style.color = "var(--bg)";
      b.onclick = () => select(group);
      grid.append(b);
    });
    select(visible.find((g) => g && g.key === selected) || visible.find((g) => g?.ids.size === max));
  }

  function activity(humans, engaged, fit) {
    const { days, start } = A.meta;
    const series = [humans, engaged, fit].map((visitors) => {
      const bins = Array(days).fill(0);
      for (const v of visitors) {
        const day = Math.floor((v.last - start) / 86400000);
        bins[Math.max(0, Math.min(days - 1, day))]++;
      }
      return bins;
    });
    const max = Math.max(1, ...series.flat());
    const x = (i) => 38 + i * 570 / (days - 1);
    const y = (v) => 151 - 136 * v / max;
    const colors = ["accent", "warn", "good"];
    const ticks = UI.ticks(max, 4).map((v) => `<path class="gridline" d="M38 ${y(v)}H608"/><text x="32" y="${y(v) + 4}" text-anchor="end">${fmt(v)}</text>`);
    const lines = series.map((bins, j) => {
      const show = document.querySelector(`[data-series="${j}"]`).getAttribute("aria-pressed") === "true";
      return `<polyline id="series-${j}" style="display:${show ? "inline" : "none"}" fill="none" stroke="var(--${colors[j]})" stroke-width="1.7" points="${bins.map((v, i) => x(i) + "," + y(v)).join(" ")}"/>`;
    });
    const labels = series[0].map((n, i) => {
      const end = start + (i + 1) * 86400000;
      const width = 570 / (days - 1);
      const label = (i % Math.ceil(days / 5) === 0 && days - i > days / 7) || i === days - 1;
      return `${label ? `<text x="${x(i)}" y="170" text-anchor="middle">${UI.date(end)}</text>` : ""}
        <rect x="${x(i) - width / 2}" width="${width}" height="153" fill="transparent" data-tip="24h ending ${UI.datetime(end)}<br>${fmt(n)} visitors · ${fmt(series[1][i])} engaged · ${fmt(series[2][i])} fit"/>`;
    });
    el("activity").innerHTML = humans.length ? `<svg viewBox="0 0 640 180" role="img" aria-label="Human visitors by last visit">${[...ticks, ...lines, ...labels].join("")}</svg>` : UI.emptyState();
  }

  function overview(vs) {
    const humans = vs.filter((v) => v.persona !== "agent");
    const engaged = humans.filter((v) => v.f.config > 0);
    const lastPlan = (v) => v.sessions.findLast((s) => s.final?.models.length)?.final;
    const fit = engaged.filter((v) => lastPlan(v)?.fit === true);
    const no = engaged.filter((v) => lastPlan(v)?.fit === false);
    const returning = humans.filter((v) => v.sessions.length > 1);
    const n = humans.length;
    el("scope").textContent = `${A.meta.days} days · human planning metrics · ${plural(vs.length - n, "agent", "agents")} in audience${A.meta.truncated ? " · partial data" : ""}`;
    el("kpis").innerHTML = [
      ["Human visitors", fmt(n), plural(new Set(humans.map((v) => v.country).filter(Boolean)).size, "country", "countries")],
      ["Engaged", fraction(engaged.length, n), fmt(engaged.length) + " changed inputs"],
      ["Found a fit", fraction(fit.length, engaged.length), fmt(fit.length) + " of " + fmt(engaged.length) + " engaged", "kn-good"],
      ["No fit", fmt(no.length), "confirmed failures", "kn-bad"],
      ["No result", fmt(engaged.length - fit.length - no.length), "no model or unknown"],
      ["Returning", fraction(returning.length, n), fmt(returning.length) + " visited again"],
    ].map(([label, value, sub, cls]) => `<div><div class="kn-k">${label}</div><div class="kn-v ${cls || ""}">${value}</div><div class="kn-s">${sub}</div></div>`).join("");
    activity(humans, engaged, fit);
    el("summary-funnel").innerHTML = [
      ["Visited", n], ["Changed inputs", engaged.length], ["Found a fit", fit.length],
      ["Fit and returned", fit.filter((v) => v.sessions.length > 1).length],
    ].map(([label, count], i) => `<div class="stage"><span>${label}</span><div><i style="width:${pct(count / (n || 1))};background:var(--${i < 2 ? "accent" : "good"})"></i></div><span>${fmt(count)}</span><span>${fraction(count, n)}</span></div>`).join("");
    const rows = placements(humans);
    el("rank-1").innerHTML = rank(rows, "model", shortModel);
    el("rank-2").innerHTML = rank(rows, "gpu", shortGpu);
    recent(humans, 8);
  }

  return { overview, controls, recent, failures, placements, matrix };
})();
