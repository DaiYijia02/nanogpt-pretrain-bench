let DATA = null;
let currentFilter = "all";
let currentMetric = "val_loss";
let currentCurveMode = "val_loss";
let sortKey = "val_loss";
let sortAsc = true;
let selectedId = null;

const METRIC_META = {
  val_loss: { label: "50M Held-Out Val Loss (nats/tok, lower is better)", fmt: (v) => v.toFixed(4), minZoom: 4.85, maxZoom: 5.50 },
  perplexity: { label: "50M Held-Out Perplexity (lower is better)", fmt: (v) => v.toFixed(1), minZoom: 130, maxZoom: 235 },
  bits_per_byte: { label: "50M Bits per Byte (BPB, lower is better)", fmt: (v) => v.toFixed(4), minZoom: 1.50, maxZoom: 1.70 },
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

function filteredEntries() {
  if (!DATA) return [];
  let rows = [...DATA.entries];
  if (currentFilter !== "all") {
    rows = rows.filter((r) => r.harness === currentFilter);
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
    tbody.innerHTML = '<tr><td colspan="10" style="text-align:center;color:var(--muted);">No runs match this filter.</td></tr>';
    return;
  }

  tbody.innerHTML = rows
    .map((r, idx) => {
      const selCls = selectedId === r.id ? "selected" : "";
      const tokStr = `${(r.train_tokens / 1e6).toFixed(2)}M`;
      const isWinner = idx === 0 && sortKey === "val_loss" && sortAsc && currentFilter === "all";
      return `
        <tr data-id="${r.id}" class="${selCls}">
          <td class="mono">#${idx + 1}</td>
          <td><span class="curve-dot" style="background:${r.color};margin-right:7px;"></span><strong>${r.label}</strong></td>
          <td class="mono">${r.harness}</td>
          <td class="mono">${r.main_model}</td>
          <td class="${isWinner ? "score-strong" : "mono"}" style="${isWinner ? "" : `color:${r.color};font-weight:700;`}">${fmtNum(r.val_loss, 4)}</td>
          <td class="mono">${fmtNum(r.val_loss_10m, 4)}</td>
          <td class="mono">${fmtNum(r.perplexity, 2)}</td>
          <td class="mono">${fmtNum(r.bits_per_byte, 4)}</td>
          <td class="mono">${tokStr} (${r.total_epochs}ep)</td>
          <td class="mono">${fmtMin(r.agent_sec)}</td>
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
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        <span class="curve-dot" style="background:${r.color};width:12px;height:12px;"></span>
        <strong style="font-size:16px;">${r.label}</strong>
        <span class="badge badge-completed">50M H100 verified</span>
      </div>
      <span class="mono" style="font-size:12px;color:var(--muted);">Run ID: ${r.run_id}</span>
    </div>
    <div class="tag-row">${tagsHtml}</div>
    <p style="margin:12px 0 0;color:var(--muted);font-size:13.5px;">${r.strategy}</p>
    ${highlightsHtml}
    <div class="detail-grid">
      <div class="detail-item"><span>50M Final / Best Val Loss</span><strong>${fmtNum(r.val_loss, 4)} / ${fmtNum(r.best_val_loss, 4)} (@${r.best_step})</strong></div>
      <div class="detail-item"><span>10M Val Loss / Local Dev</span><strong>${fmtNum(r.val_loss_10m, 4)} / ${fmtNum(r.local_dev_loss, 4)}</strong></div>
      <div class="detail-item"><span>Submitted Corpus</span><strong>${fmtInt(r.train_tokens)} tok (${fmtInt(r.train_docs)} docs · ${r.total_epochs} ep)</strong></div>
      <div class="detail-item"><span>Format Alignment (vs Val 13.1 / 0.0)</span><strong>${r.avg_nl} \\n · ${r.avg_dbl_nl} \\n\\n · ${r.bp_hits} bp hits</strong></div>
      <div class="detail-item"><span>Synthetic Data</span><strong>${r.synth_summary}</strong></div>
      <div class="detail-item"><span>Agent / H100 50M Eval Time</span><strong>${fmtMin(r.agent_sec)} / ${r.verifier_sec}s</strong></div>
    </div>
    ${scriptsHtml}
  `;
}

function renderBarChart() {
  const container = document.getElementById("bar-chart");
  const meta = METRIC_META[currentMetric];
  document.getElementById("chart-metric-label").textContent = meta.label;
  const rows = [...DATA.entries].sort((a, b) => a[currentMetric] - b[currentMetric]);

  const minVal = Math.min(meta.minZoom, ...rows.map((c) => c[currentMetric] * 0.98));
  const maxVal = Math.max(meta.maxZoom, ...rows.map((c) => c[currentMetric])) * 1.01;
  container.innerHTML = rows
    .map((c) => {
      const pct = Math.max(12, Math.min(100, ((c[currentMetric] - minVal) / (maxVal - minVal)) * 100));
      const color = c.color || "#38bdf8";
      return `
        <div class="bar-row">
          <div class="bar-meta">
            <span><strong>${c.label}</strong></span>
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
  const field = currentCurveMode; // "val_loss" or "train_loss"
  const withCurves = DATA.entries.filter((e) => e.curve && e.curve.length >= 2);
  if (!withCurves.length) {
    svg.innerHTML = '<text x="20" y="90" fill="#93a4bf" font-size="13">No 50M curves found.</text>';
    return;
  }

  // Start plotting from step 200 (3.28M tok) for crisp vertical zoom, or step 100 for val_loss
  const startStep = field === "val_loss" ? 100 : 200;
  const W = 640, H = 290, PAD = { l: 50, r: 20, t: 18, b: 36 };
  const allPts = withCurves.flatMap((e) => e.curve.filter((p) => p.step >= startStep));
  const maxTok = 50.0;
  const minLoss = Math.floor((Math.min(...allPts.map((p) => p[field])) - 0.12) * 5) / 5;
  const maxLoss = Math.ceil((Math.max(...allPts.map((p) => p[field])) + 0.12) * 5) / 5;
  const x = (tokM) => PAD.l + (tokM / maxTok) * (W - PAD.l - PAD.r);
  const y = (l) => H - PAD.b - ((l - minLoss) / Math.max(0.1, maxLoss - minLoss)) * (H - PAD.t - PAD.b);

  let grid = "";
  for (let i = 0; i <= 5; i++) {
    const lv = minLoss + ((maxLoss - minLoss) * i) / 5;
    const py = y(lv);
    grid += `<line x1="${PAD.l}" y1="${py.toFixed(1)}" x2="${W - PAD.r}" y2="${py.toFixed(1)}" stroke="#1f2d45" stroke-dasharray="3,3"/>`;
    grid += `<text x="${PAD.l - 8}" y="${(py + 4).toFixed(1)}" text-anchor="end" fill="#93a4bf" font-size="11" font-family="monospace">${lv.toFixed(2)}</text>`;
  }
  [0, 10, 20, 30, 40, 50].forEach((tm) => {
    const px = x(tm);
    grid += `<line x1="${px.toFixed(1)}" y1="${PAD.t}" x2="${px.toFixed(1)}" y2="${H - PAD.b}" stroke="#192438"/>`;
    grid += `<text x="${px.toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="#93a4bf" font-size="11" font-family="monospace">${tm}M</text>`;
  });

  // 10M-token vertical reference marker (step 611)
  const x10 = x(10.01);
  grid += `<line x1="${x10.toFixed(1)}" y1="${PAD.t}" x2="${x10.toFixed(1)}" y2="${H - PAD.b}" stroke="#475569" stroke-dasharray="4,4" stroke-width="1.2"/>`;
  grid += `<text x="${(x10 + 5).toFixed(1)}" y="${PAD.t + 12}" fill="#94a3b8" font-size="10.5" font-family="monospace">10M tok (step 611)</text>`;

  const lines = withCurves
    .map((e) => {
      const color = e.color || "#38bdf8";
      const isOracle = e.harness === "oracle";
      const dash = isOracle ? 'stroke-dasharray="6,4"' : "";
      const width = e.id === "claude-kimi31" ? "2.8" : "2.1";
      const filt = e.curve.filter((p) => p.step >= startStep);
      const pts = filt.map((p) => `${x(p.tokens_m).toFixed(1)},${y(p[field]).toFixed(1)}`).join(" ");
      // Interactive dots every 5 checkpoints + 10M + final
      const keyDots = filt
        .filter((p, idx) => idx % 4 === 0 || p.step === 611 || idx === filt.length - 1)
        .map((p) => `<circle cx="${x(p.tokens_m).toFixed(1)}" cy="${y(p[field]).toFixed(1)}" r="3.1" fill="${color}"><title>${e.label} @ ${p.tokens_m}M tok (step ${p.step}): ${field}=${p[field].toFixed(4)}</title></circle>`)
        .join("");
      return `<polyline fill="none" stroke="${color}" stroke-width="${width}" ${dash} points="${pts}"/>${keyDots}`;
    })
    .join("");

  svg.innerHTML = grid + lines;
  legend.innerHTML = withCurves
    .map((e) => {
      const endVal = field === "val_loss" ? e.val_loss : e.final_train_loss;
      return `<span class="curve-legend-item"><span class="curve-dot" style="background:${e.color}"></span><strong>${e.label}</strong> <span class="mono">(${endVal.toFixed(3)})</span></span>`;
    })
    .join("");
}

function renderDeepDives() {
  const wrap = document.getElementById("deep-dives");
  const agents = DATA.entries.filter((e) => e.harness !== "oracle");
  agents.sort((a, b) => a.val_loss - b.val_loss);

  wrap.innerHTML = agents
    .map((r, i) => {
      const tags = (r.pipeline_tags || []).map((t) => `<span class="tag">${t}</span>`).join("");
      const bullets = (r.highlights || []).map((h) => `<li>${h}</li>`).join("");
      const ablHtml = (r.ablations || []).length
        ? `
          <div>
            <div style="font-size:11px;color:var(--muted);text-transform:uppercase;margin-bottom:6px;letter-spacing:0.05em;">Agent's Local 10M GPU Ablations (smoke_train.py on dev_sample)</div>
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
                <span class="mono" style="color:${r.color};font-weight:700;">#${i + 1}</span>
                <h3 style="margin:0;font-size:17px;">${r.label}</h3>
                <span class="mono" style="font-size:11.5px;color:var(--muted);">(${r.harness})</span>
              </div>
              <div class="mono" style="font-size:12px;color:var(--muted);margin-top:3px;">
                ${r.main_model} &rarr; synth: ${r.synth_model}
              </div>
            </div>
            <div class="deep-score">
              <div class="big" style="color:${r.color}">${r.val_loss.toFixed(4)}</div>
              <div class="sub">50M Val · PPL ${r.perplexity.toFixed(1)} · BPB ${r.bits_per_byte.toFixed(4)} · @10M ${r.val_loss_10m.toFixed(3)}</div>
            </div>
          </div>
          <div class="tag-row" style="margin-top:0;">${tags}</div>
          <ul class="highlights-list">${bullets}</ul>
          ${ablHtml}
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;padding-top:6px;border-top:1px solid rgba(34,48,74,0.6);font-size:12px;color:var(--muted);">
            <span>Corpus: <strong class="mono" style="color:var(--text)">${fmtInt(r.train_docs)} docs · ${(r.train_tokens / 1e6).toFixed(2)}M tok</strong> · ${r.avg_nl} \\n / ${r.avg_dbl_nl} \\n\\n · ${r.bp_hits} bp</span>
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

  document.querySelectorAll("[data-curve]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-curve]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentCurveMode = btn.dataset.curve;
      renderLossCurve();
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
  document.getElementById("updated-at").textContent = `50M-Token H100 Evaluation (3,052 steps · ${DATA.entries.length} completed runs) · Click any row to inspect trace details`;
  renderTable();
  renderBarChart();
  renderLossCurve();
  renderDeepDives();
  renderCorpusComposition();
  bindEvents();
}

init();
