let DATA = null;
let currentFilter = "all";
let currentMetric = "val_loss";
let sortKey = "val_loss";
let sortAsc = true;
let selectedId = null;

const METRIC_META = {
  val_loss: { label: "Held-Out Val Loss (nats/tok, lower is better)", fmt: (v) => v.toFixed(4), maxRef: 8.5, lowerBetter: true },
  perplexity: { label: "Held-Out Perplexity (lower is better)", fmt: (v) => v.toFixed(1), maxRef: 1200, lowerBetter: true },
  bits_per_byte: { label: "Bits per Byte (BPB, lower is better)", fmt: (v) => v.toFixed(4), maxRef: 3.0, lowerBetter: true },
};

function fmtNum(v, digits = 4) {
  return v === null || v === undefined ? "—" : Number(v).toFixed(digits);
}

function fmtInt(v) {
  return v === null || v === undefined ? "—" : Number(v).toLocaleString();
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
    if (["completed", "running", "queued"].includes(currentFilter)) {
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
    tbody.innerHTML = '<tr><td colspan="10" style="text-align:center;color:var(--muted);">No runs match this filter.</td></tr>';
    return;
  }

  let rank = 0;
  tbody.innerHTML = rows
    .map((r) => {
      const hasScore = r.val_loss !== null && r.val_loss !== undefined;
      const rankLabel = hasScore ? `#${++rank}` : "—";
      const timeStr = r.agent_sec !== null ? `${Math.round(r.agent_sec)}s / ${Math.round(r.verifier_sec || 0)}s` : "—";
      const dataStr = r.train_tokens ? `${(r.train_tokens / 1e6).toFixed(2)}M tok (${fmtInt(r.train_docs)})` : "—";
      return `
        <tr data-id="${r.id}">
          <td class="mono">${rankLabel}</td>
          <td><strong>${r.label}</strong></td>
          <td class="mono">${r.harness}</td>
          <td class="mono">${r.main_model}</td>
          <td class="mono">${r.synth_model}</td>
          <td class="${hasScore ? "score-strong" : "mono"}">${fmtNum(r.val_loss, 4)}</td>
          <td class="mono">${fmtNum(r.reward, 4)}</td>
          <td class="mono">${fmtNum(r.perplexity, 2)}</td>
          <td class="mono">${fmtNum(r.bits_per_byte, 4)}</td>
          <td>${statusBadge(r.status)}</td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("tr[data-id]").forEach((tr) => {
    tr.addEventListener("click", () => {
      selectedId = tr.dataset.id;
      renderDetail();
    });
  });

  if (!selectedId && rows.length) {
    selectedId = rows[0].id;
  }
  renderDetail();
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
  box.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <div>
        <strong style="font-size:15px;">${r.label}</strong>
        <span style="margin-left:10px;">${statusBadge(r.status)}</span>
      </div>
      <span class="mono" style="font-size:12px;color:var(--muted);">Run ID: ${r.run_id}</span>
    </div>
    <p style="margin:10px 0 0;color:var(--muted);font-size:13.5px;">${r.strategy}</p>
    <div class="detail-grid">
      <div class="detail-item"><span>Dataset Version</span><strong>${r.dataset_version}</strong></div>
      <div class="detail-item"><span>Submitted Corpus</span><strong>${r.train_tokens ? `${fmtInt(r.train_tokens)} tokens (${fmtInt(r.train_docs)} docs)` : "Pending"}</strong></div>
      <div class="detail-item"><span>Agent / Verifier Time</span><strong>${r.agent_sec !== null ? `${r.agent_sec}s / ${r.verifier_sec}s` : "Pending"}</strong></div>
      <div class="detail-item"><span>Hardware</span><strong>${r.device}</strong></div>
    </div>
  `;
}

function renderBarChart() {
  const container = document.getElementById("bar-chart");
  const meta = METRIC_META[currentMetric];
  document.getElementById("chart-metric-label").textContent = meta.label;
  const completed = DATA.entries.filter((e) => e[currentMetric] !== null && e[currentMetric] !== undefined);
  completed.sort((a, b) => a[currentMetric] - b[currentMetric]);

  if (!completed.length) {
    container.innerHTML = '<p style="color:var(--muted);font-size:13px;">Waiting for completed runs...</p>';
    return;
  }
  const maxVal = Math.max(meta.maxRef, ...completed.map((c) => c[currentMetric])) * 1.05;
  container.innerHTML = completed
    .map((c) => {
      const pct = Math.min(100, (c[currentMetric] / maxVal) * 100);
      return `
        <div class="bar-row">
          <div class="bar-meta">
            <span><strong>${c.label}</strong> <span style="color:var(--muted);font-size:12px;">(${c.dataset_version})</span></span>
            <span class="mono">${meta.fmt(c[currentMetric])}</span>
          </div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
        </div>
      `;
    })
    .join("");
}

function renderLossCurve() {
  const svg = document.getElementById("loss-svg");
  const withCurves = DATA.entries.filter((e) => e.train_loss_curve && e.train_loss_curve.length >= 2);
  if (!withCurves.length) {
    svg.innerHTML = '<text x="20" y="90" fill="#93a4bf" font-size="13">No training curves recorded yet.</text>';
    return;
  }
  const W = 520, H = 200, PAD = { l: 46, r: 18, t: 18, b: 32 };
  const allPts = withCurves.flatMap((e) => e.train_loss_curve);
  const maxStep = Math.max(...allPts.map((p) => p.step), 611);
  const minLoss = Math.floor((Math.min(...allPts.map((p) => p.loss)) - 0.3) * 2) / 2;
  const maxLoss = Math.ceil((Math.max(...allPts.map((p) => p.loss)) + 0.3) * 2) / 2;
  const x = (s) => PAD.l + (s / maxStep) * (W - PAD.l - PAD.r);
  const y = (l) => H - PAD.b - ((l - minLoss) / Math.max(0.1, maxLoss - minLoss)) * (H - PAD.t - PAD.b);
  const colors = ["#38bdf8", "#22c55e", "#a78bfa", "#f59e0b", "#fb7185"];

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const lv = minLoss + ((maxLoss - minLoss) * i) / 4;
    const py = y(lv);
    grid += `<line x1="${PAD.l}" y1="${py}" x2="${W - PAD.r}" y2="${py}" stroke="#1f2d45" stroke-dasharray="3,3"/>`;
    grid += `<text x="${PAD.l - 8}" y="${py + 4}" text-anchor="end" fill="#93a4bf" font-size="11" font-family="monospace">${lv.toFixed(1)}</text>`;
  }
  [0, 200, 400, 600].forEach((st) => {
    const px = x(st);
    grid += `<text x="${px}" y="${H - 10}" text-anchor="middle" fill="#93a4bf" font-size="11" font-family="monospace">${st}</text>`;
  });

  const lines = withCurves
    .map((e, idx) => {
      const color = colors[idx % colors.length];
      const pts = e.train_loss_curve.map((p) => `${x(p.step).toFixed(1)},${y(p.loss).toFixed(1)}`).join(" ");
      const dots = e.train_loss_curve
        .map((p) => `<circle cx="${x(p.step).toFixed(1)}" cy="${y(p.loss).toFixed(1)}" r="3.5" fill="${color}"/>`)
        .join("");
      return `<polyline fill="none" stroke="${color}" stroke-width="2.5" points="${pts}"/>${dots}`;
    })
    .join("");

  svg.innerHTML = grid + lines;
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
  document.getElementById("updated-at").textContent = `Updated: ${DATA.benchmark.updated_at}`;
  renderTable();
  renderBarChart();
  renderLossCurve();
  renderCorpusComposition();
  bindEvents();
}

init();
