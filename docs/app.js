let DATA = null;
let currentFilter = "all";
let currentMetric = "val_loss";
let sortKey = "val_loss";
let sortAsc = true;
let selectedId = null;

const METRIC_META = {
  val_loss: { label: "Held-Out Val Loss (nats/tok, lower is better)", fmt: (v) => v.toFixed(4), minZoom: 5.8, maxZoom: 6.5 },
  perplexity: { label: "Held-Out Perplexity (lower is better)", fmt: (v) => v.toFixed(1), minZoom: 350, maxZoom: 600 },
  bits_per_byte: { label: "Bits per Byte (BPB, lower is better)", fmt: (v) => v.toFixed(4), minZoom: 1.75, maxZoom: 2.05 },
};

function fmtNum(v, digits = 4) {
  return v === null || v === undefined ? "—" : Number(v).toFixed(digits);
}

function fmtInt(v) {
  return v === null || v === undefined ? "—" : Number(v).toLocaleString();
}

function fmtMin(sec) {
  return sec === null || sec === undefined ? "—" : `${(sec / 60).toFixed(1)}m`;
}

function statusBadge(status) {
  const cls = `badge badge-${status}`;
  const dot = status === "running" ? '<span class="pulse"></span>' : "";
  return `<span class="${cls}">${dot}${status}</span>`;
}

function filteredEntries() {
  if (!DATA) return [];
  let rows = [...DATA.entries];
  if (currentFilter !== "all") {
    if (["completed", "running", "error"].includes(currentFilter)) {
      rows = rows.filter((r) => r.status === currentFilter);
    } else {
      rows = rows.filter((r) => r.harness === currentFilter);
    }
  }
  rows.sort((a, b) => {
    const av = a[sortKey];
    const bv = b[sortKey];
    if (av === null || av === undefined) return 1;
    if (bv === null || bv === undefined) return -1;
    if (typeof av === "string") return sortAsc ? av.localeCompare(bv) : bv.localeCompare(av);
    return sortAsc ? av - bv : bv - av;
  });
  return rows;
}

function renderTable() {
  const tbody = document.getElementById("lb-body");
  const rows = filteredEntries();
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="11" style="text-align:center;color:var(--muted);">No runs match this filter.</td></tr>';
    return;
  }

  let rank = 0;
  tbody.innerHTML = rows
    .map((r) => {
      const hasScore = r.val_loss !== null && r.val_loss !== undefined;
      const isPenalty = hasScore && r.val_loss >= 11.9;
      const rankLabel = hasScore ? `#${++rank}` : "—";
      const scoreCls = !hasScore ? "mono" : (isPenalty ? "score-penalty" : "score-strong");
      const tokStr = r.train_tokens ? `${(r.train_tokens / 1e6).toFixed(2)}M` : (r.train_tokens === 0 ? "0" : "—");
      const selCls = selectedId === r.id ? "selected" : "";
      return `
        <tr data-id="${r.id}" class="${selCls}">
          <td class="mono">${rankLabel}</td>
          <td><strong>${r.label}</strong></td>
          <td class="mono">${r.harness}</td>
          <td class="mono">${r.main_model}</td>
          <td class="${scoreCls}">${fmtNum(r.val_loss, 4)}</td>
          <td class="mono">${fmtNum(r.local_dev_loss, 3)}</td>
          <td class="mono">${fmtNum(r.perplexity, 1)}</td>
          <td class="mono">${fmtNum(r.bits_per_byte, 4)}</td>
          <td class="mono">${tokStr}</td>
          <td class="mono">${fmtMin(r.agent_sec)}</td>
          <td>${statusBadge(r.status)}</td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("tr[data-id]").forEach((tr) => {
    tr.addEventListener("click", () => {
      selectedId = tr.dataset.id;
      renderTable();
      renderDetail();
    });
  });

  if (!selectedId && rows.length) {
    selectedId = rows[0].id;
    renderDetail();
  }
}

function renderDetail() {
  const box = document.getElementById("run-detail");
  if (!DATA || !selectedId) {
    box.style.display = "none";
    return;
  }
  const r = DATA.entries.find((e) => e.id === selectedId);
  if (!r) return;
  box.style.display = "block";

  const tagsHtml = (r.pipeline_tags || []).map((t) => `<span class="tag">${t}</span>`).join("");
  const scriptsHtml = (r.workspace_scripts || []).length
    ? `<div style="margin-top:12px;"><span style="font-size:11px;color:var(--muted);text-transform:uppercase;display:block;margin-bottom:6px;">Authored Pipeline Scripts</span><div class="script-pills">${r.workspace_scripts.map((s) => `<span class="script-pill">${s}</span>`).join("")}</div></div>`
    : "";
  const highlightsHtml = (r.highlights || []).length
    ? `<ul class="highlights-list" style="margin-top:12px;">${r.highlights.map((h) => `<li>${h}</li>`).join("")}</ul>`
    : "";

  box.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <div>
        <strong style="font-size:16px;">${r.label}</strong>
        <span style="margin-left:10px;">${statusBadge(r.status)}</span>
      </div>
      <span class="mono" style="font-size:12px;color:var(--muted);">Valkyrie Run ID: ${r.run_id}</span>
    </div>
    <div class="tag-row">${tagsHtml}</div>
    <p style="margin:12px 0 0;color:var(--muted);font-size:13.5px;">${r.strategy}</p>
    ${highlightsHtml}
    <div class="detail-grid">
      <div class="detail-item"><span>Held-Out Val Loss / PPL</span><strong>${r.val_loss !== null ? `${fmtNum(r.val_loss, 4)} / ${fmtNum(r.perplexity, 1)}` : "Pending"}</strong></div>
      <div class="detail-item"><span>Local Dev Proxy Loss</span><strong>${r.local_dev_loss !== null ? fmtNum(r.local_dev_loss, 3) : "—"}</strong></div>
      <div class="detail-item"><span>Submitted Corpus</span><strong>${r.train_tokens ? `${fmtInt(r.train_tokens)} tok (${fmtInt(r.train_docs)} docs)` : (r.train_tokens === 0 ? "Missing train.jsonl" : "Pending")}</strong></div>
      <div class="detail-item"><span>Synthetic Data Used</span><strong>${r.synth_summary || "—"}</strong></div>
      <div class="detail-item"><span>Agent / Verifier Time</span><strong>${r.agent_sec !== null ? `${fmtMin(r.agent_sec)} / ${fmtMin(r.verifier_sec)}` : "Pending"}</strong></div>
      <div class="detail-item"><span>Tool Calls / Trace Events</span><strong>${r.tool_calls !== null ? `${r.tool_calls} calls / ${fmtInt(r.trace_lines)} events` : "—"}</strong></div>
    </div>
    ${scriptsHtml}
  `;
}

function renderBarChart() {
  const container = document.getElementById("bar-chart");
  const meta = METRIC_META[currentMetric];
  document.getElementById("chart-metric-label").textContent = meta.label + " (excluding penalty score 12.0 for scale clarity)";
  const valid = DATA.entries.filter((e) => e[currentMetric] !== null && e[currentMetric] !== undefined && e.val_loss < 11.9);
  valid.sort((a, b) => a[currentMetric] - b[currentMetric]);

  if (!valid.length) {
    container.innerHTML = '<p style="color:var(--muted);font-size:13px;">Waiting for completed runs...</p>';
    return;
  }
  const minVal = Math.min(meta.minZoom, ...valid.map((c) => c[currentMetric] * 0.98));
  const maxVal = Math.max(meta.maxZoom, ...valid.map((c) => c[currentMetric])) * 1.01;
  container.innerHTML = valid
    .map((c) => {
      const pct = Math.max(12, Math.min(100, ((c[currentMetric] - minVal) / (maxVal - minVal)) * 100));
      const color = c.color || "#38bdf8";
      return `
        <div class="bar-row">
          <div class="bar-meta">
            <span><strong>${c.label}</strong> <span style="color:var(--muted);font-size:11.5px;">(${c.dataset_version})</span></span>
            <span class="mono" style="color:${color};font-weight:700;">${meta.fmt(c[currentMetric])}</span>
          </div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${color};"></div></div>
        </div>
      `;
    })
    .join("");
}

function renderLossCurve() {
  const svg = document.getElementById("loss-svg");
  const legend = document.getElementById("curve-legend");
  const withCurves = DATA.entries.filter((e) => e.train_loss_curve && e.train_loss_curve.length >= 2);
  if (!withCurves.length) {
    svg.innerHTML = '<text x="20" y="90" fill="#93a4bf" font-size="13">No training curves recorded yet.</text>';
    return;
  }
  const W = 540, H = 220, PAD = { l: 46, r: 18, t: 16, b: 32 };
  const allPts = withCurves.flatMap((e) => e.train_loss_curve);
  const maxStep = Math.max(...allPts.map((p) => p.step), 611);
  const minLoss = Math.floor((Math.min(...allPts.map((p) => p.loss)) - 0.15) * 4) / 4;
  const maxLoss = Math.ceil((Math.max(...allPts.map((p) => p.loss)) + 0.15) * 4) / 4;
  const x = (s) => PAD.l + (s / maxStep) * (W - PAD.l - PAD.r);
  const y = (l) => H - PAD.b - ((l - minLoss) / Math.max(0.1, maxLoss - minLoss)) * (H - PAD.t - PAD.b);

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const lv = minLoss + ((maxLoss - minLoss) * i) / 4;
    const py = y(lv);
    grid += `<line x1="${PAD.l}" y1="${py}" x2="${W - PAD.r}" y2="${py}" stroke="#1f2d45" stroke-dasharray="3,3"/>`;
    grid += `<text x="${PAD.l - 8}" y="${py + 4}" text-anchor="end" fill="#93a4bf" font-size="11" font-family="monospace">${lv.toFixed(2)}</text>`;
  }
  [100, 200, 300, 400, 500, 611].forEach((st) => {
    const px = x(st);
    grid += `<text x="${px}" y="${H - 10}" text-anchor="middle" fill="#93a4bf" font-size="11" font-family="monospace">${st}</text>`;
  });

  const lines = withCurves
    .map((e) => {
      const color = e.color || "#38bdf8";
      const dash = e.harness === "oracle" ? 'stroke-dasharray="5,4"' : "";
      const pts = e.train_loss_curve.map((p) => `${x(p.step).toFixed(1)},${y(p.loss).toFixed(1)}`).join(" ");
      const dots = e.train_loss_curve
        .map((p) => `<circle cx="${x(p.step).toFixed(1)}" cy="${y(p.loss).toFixed(1)}" r="3.2" fill="${color}"><title>${e.label} @ step ${p.step}: ${p.loss.toFixed(4)}</title></circle>`)
        .join("");
      return `<polyline fill="none" stroke="${color}" stroke-width="2.4" ${dash} points="${pts}"/>${dots}`;
    })
    .join("");

  svg.innerHTML = grid + lines;
  legend.innerHTML = withCurves
    .map((e) => `<span class="curve-legend-item"><span class="curve-dot" style="background:${e.color}"></span>${e.label} (${e.val_loss.toFixed(3)})</span>`)
    .join("");
}

function renderDeepDives() {
  const wrap = document.getElementById("deep-dives");
  const interesting = DATA.entries.filter((e) => e.status === "completed" && e.harness !== "oracle");
  interesting.sort((a, b) => a.val_loss - b.val_loss);

  wrap.innerHTML = interesting
    .map((r) => {
      const isPenalty = r.val_loss >= 11.9;
      const scoreColor = isPenalty ? "var(--rose)" : (r.color || "var(--green)");
      const tags = (r.pipeline_tags || []).map((t) => `<span class="tag">${t}</span>`).join("");
      const bullets = (r.highlights || []).map((h) => `<li>${h}</li>`).join("");
      const ablHtml = (r.ablations || []).length
        ? `
          <div>
            <div style="font-size:11px;color:var(--muted);text-transform:uppercase;margin-bottom:6px;letter-spacing:0.05em;">Agent's Local GPU Ablations (smoke_train.py on dev_sample)</div>
            <table class="mini-table">
              <thead><tr><th>Candidate Dataset</th><th>Tokens</th><th>Local Dev Loss</th></tr></thead>
              <tbody>
                ${r.ablations.map((a) => `<tr><td>${a.candidate}</td><td class="mono">${a.tokens}</td><td class="mono">${a.dev_loss}</td></tr>`).join("")}
              </tbody>
            </table>
          </div>
        `
        : "";
      const scripts = (r.workspace_scripts || []).length
        ? `<div class="script-pills">${r.workspace_scripts.map((s) => `<span class="script-pill">${s}</span>`).join("")}</div>`
        : "";

      return `
        <article class="deep-card">
          <div class="deep-head">
            <div>
              <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                <h3 style="margin:0;font-size:17px;">${r.label}</h3>
                <span class="mono" style="font-size:11.5px;color:var(--muted);">(${r.harness})</span>
              </div>
              <div class="mono" style="font-size:12px;color:var(--muted);margin-top:3px;">
                ${r.main_model} &rarr; synth: ${r.synth_model}
              </div>
            </div>
            <div class="deep-score">
              <div class="big" style="color:${scoreColor}">${isPenalty ? "12.00 (Fail)" : r.val_loss.toFixed(4)}</div>
              <div class="sub">${isPenalty ? "Missing train.jsonl" : `PPL ${r.perplexity.toFixed(1)} · BPB ${r.bits_per_byte.toFixed(4)} · Dev ${fmtNum(r.local_dev_loss, 3)}`}</div>
            </div>
          </div>
          <div class="tag-row" style="margin-top:0;">${tags}</div>
          <ul class="highlights-list">${bullets}</ul>
          ${ablHtml}
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;padding-top:6px;border-top:1px solid rgba(34,48,74,0.6);font-size:12px;color:var(--muted);">
            <span>${r.train_tokens ? `Submitted: <strong class="mono" style="color:var(--text)">${fmtInt(r.train_docs)} docs · ${(r.train_tokens / 1e6).toFixed(2)}M tok</strong> (med ${fmtInt(r.doc_chars_median)} chars)` : "No submission written"}</span>
            <span class="mono">${fmtMin(r.agent_sec)} agent · ${r.tool_calls} tool calls</span>
          </div>
          ${scripts}
        </article>
      `;
    })
    .join("");
}

function renderCorpusComposition() {
  const bar = document.getElementById("corpus-bar");
  const legend = document.getElementById("corpus-legend");
  const total = DATA.corpus_composition.reduce((s, c) => s + c.docs, 0);

  bar.innerHTML = DATA.corpus_composition
    .map((c) => {
      const pct = (c.docs / total) * 100;
      return `<div class="stacked-seg" style="width:${pct.toFixed(2)}%;background:${c.color}" title="${c.label}: ${c.docs.toLocaleString()} docs (${pct.toFixed(1)}%)"></div>`;
    })
    .join("");

  legend.innerHTML = DATA.corpus_composition
    .map((c) => {
      const pct = ((c.docs / total) * 100).toFixed(1);
      return `
        <div class="legend-item">
          <div class="legend-swatch" style="background:${c.color}"></div>
          <div>
            <div><strong>${c.label}</strong> <span class="mono" style="color:var(--muted);font-size:12px;">${c.docs.toLocaleString()} (${pct}%)</span></div>
            <div class="legend-note">${c.note}</div>
          </div>
        </div>
      `;
    })
    .join("");
}

function bindEvents() {
  document.querySelectorAll("[data-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-filter]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentFilter = btn.dataset.filter;
      renderTable();
    });
  });

  document.querySelectorAll("[data-metric]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-metric]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentMetric = btn.dataset.metric;
      renderBarChart();
    });
  });

  document.querySelectorAll("th[data-sort]").forEach((th) => {
    th.addEventListener("click", () => {
      const key = th.dataset.sort;
      if (sortKey === key) sortAsc = !sortAsc;
      else {
        sortKey = key;
        sortAsc = key !== "reward";
      }
      renderTable();
    });
  });

  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const code = btn.parentElement.querySelector("code").textContent;
      navigator.clipboard.writeText(code).then(() => {
        const orig = btn.textContent;
        btn.textContent = "Copied!";
        setTimeout(() => (btn.textContent = orig), 1400);
      });
    });
  });
}

async function init() {
  const resp = await fetch("./data/leaderboard.json");
  DATA = await resp.json();
  document.getElementById("updated-at").textContent = `Updated: ${DATA.benchmark.updated_at} · Click any row to inspect trace details`;
  renderTable();
  renderBarChart();
  renderLossCurve();
  renderDeepDives();
  renderCorpusComposition();
  bindEvents();
}

init();
