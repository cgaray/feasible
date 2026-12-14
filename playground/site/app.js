// Interactive frontend for the `feasible` WebAssembly playground.

const PRESETS = [
  {
    id: 'lp',
    label: 'Linear Program (LP)',
    format: 'lp',
    model: `\\ Resource allocation LP — try Solve (for primal + duals) or Exact LP (exact 2200/3)
Maximize
  profit: 10 x + 6 y + 4 z
Subject To
  labor:    x + y + z <= 100
  material: 10 x + 4 y + 5 z <= 600
  machine:  2 x + 2 y + 6 z <= 300
End
`,
  },
  {
    id: 'mip',
    label: 'Capital Budgeting (0-1 MIP)',
    format: 'lp',
    model: `\\ Select projects to maximize NPV within budget and mutual-exclusivity rules
Maximize
  npv: 18 alpha + 25 beta + 14 gamma + 31 delta + 19 epsilon + 22 zeta
Subject To
  budget:     12 alpha + 18 beta + 10 gamma + 24 delta + 14 epsilon + 16 zeta <= 50
  team_limit: alpha + beta + gamma + delta + epsilon + zeta <= 3
  exclusive:  beta + delta <= 1
  prereq:     zeta - alpha <= 0
Binaries
  alpha beta gamma delta epsilon zeta
End
`,
  },
  {
    id: 'qp',
    label: 'Portfolio Optimization (Convex QP)',
    format: 'lp',
    model: `\\ Minimize risk - return with CPLEX LP quadratic block [ ... ] / 2
Minimize
  obj: -0.12 a - 0.10 b - 0.07 c + [ 0.40 a ^ 2 + 0.12 a * b + 0.30 b ^ 2 + 0.08 b * c + 0.16 c ^ 2 ] / 2
Subject To
  fully_invested: a + b + c = 1
  min_return:     0.12 a + 0.10 b + 0.07 c >= 0.095
Bounds
  0 <= a <= 0.6
  0 <= b <= 0.6
  0 <= c <= 0.6
End
`,
  },
  {
    id: 'miqp',
    label: 'Quadratic Integer Program (Convex MIQP)',
    format: 'lp',
    model: `\\ Convex MIQP: track target production levels in integer batches
Minimize
  cost: -14 x - 20 y - 10 z + [ 4 x ^ 2 - 2 x * y + 6 y ^ 2 + 4 z ^ 2 ] / 2
Subject To
  capacity: 2 x + 3 y + z <= 11
  demand:   x + y + z >= 4
Generals
  x y z
End
`,
  },
  {
    id: 'miqcp',
    label: 'QCP + Indicators + SOS1 (MIQCP)',
    format: 'lp',
    model: `\\ Convex quadratic constraint + indicator implication + SOS1 group
Minimize
  obj: -x - 2 y + 5 z
Subject To
  disk: [ x ^ 2 + y ^ 2 ] <= 4
  ind1: z = 1 -> x + y >= 2.5
Bounds
  x free
  y free
Binary
  z
SOS
  s1: S1 :: x : 1  y : 2
End
`,
  },
  {
    id: 'iis',
    label: 'Infeasible Schedule (IIS)',
    format: 'lp',
    model: `\\ Click "Explain IIS" to isolate the minimal conflicting constraints
Minimize
  cost: 5 morning + 7 afternoon + 9 night + 3 backup
Subject To
  min_coverage:   morning + afternoon + night >= 20
  morning_cap:    morning <= 6
  afternoon_cap:  afternoon <= 7
  night_cap:      night <= 5
  unrelated_rule: backup >= 2
End
`,
  },
  {
    id: 'exact',
    label: 'Exact Rational LP / MIP (--exact)',
    format: 'lp',
    model: `\\ Click "Exact" to solve in exact arbitrary-precision rational arithmetic
Maximize
  obj: x + 2 y
Subject To
  c1: 3 x + y <= 7
  c2: x + 4 y <= 11
End
`,
  },
  {
    id: 'mps',
    label: 'Free MPS Format (Convert ↔ LP)',
    format: 'mps',
    model: `* Free-MPS diet/blending example — try Solve or Convert to LP
NAME          BLEND
OBJSENSE
  MIN
ROWS
 N  cost
 G  protein
 G  vitamin
 L  sodium
COLUMNS
    oats      cost      3.0   protein   4.0
    oats      vitamin   2.0   sodium    1.0
    beans     cost      4.0   protein   8.0
    beans     vitamin   1.0   sodium    2.0
    greens    cost      2.5   protein   2.0
    greens    vitamin   6.0   sodium    1.0
RHS
    rhs       protein   16.0  vitamin   12.0
    rhs       sodium    7.0
ENDATA
`,
  },
];

// DOM elements
const els = {
  versionPill: document.getElementById('version-pill'),
  themeToggle: document.getElementById('theme-toggle'),
  presetSelect: document.getElementById('preset-select'),
  formatSelect: document.getElementById('format-select'),
  fileInput: document.getElementById('file-input'),
  shareBtn: document.getElementById('share-btn'),
  dropZone: document.getElementById('drop-zone'),
  editor: document.getElementById('model-editor'),
  solveBtn: document.getElementById('solve-btn'),
  iisBtn: document.getElementById('iis-btn'),
  exactBtn: document.getElementById('exact-btn'),
  convertBtn: document.getElementById('convert-btn'),
  stopBtn: document.getElementById('stop-btn'),
  optRelax: document.getElementById('opt-relax'),
  optPresolve: document.getElementById('opt-presolve'),
  optSens: document.getElementById('opt-sens'),
  optCert: document.getElementById('opt-cert'),
  optMethod: document.getElementById('opt-method'),
  optGap: document.getElementById('opt-gap'),
  statusCard: document.getElementById('status-card'),
  statusBadge: document.getElementById('status-badge'),
  statusObjective: document.getElementById('status-objective'),
  statusMeta: document.getElementById('status-meta'),
  statusExtra: document.getElementById('status-extra'),
  tabs: document.querySelectorAll('.tab'),
  panels: document.querySelectorAll('.panel'),
  varFilter: document.getElementById('var-filter'),
  showZeros: document.getElementById('show-zeros'),
  violationsNote: document.getElementById('violations-note'),
  solutionContent: document.getElementById('solution-content'),
  dualsContent: document.getElementById('duals-content'),
  iisContent: document.getElementById('iis-content'),
  infoContent: document.getElementById('info-content'),
  artifactTitle: document.getElementById('artifact-title'),
  artifactVerifyBtn: document.getElementById('artifact-verify-btn'),
  artifactLoadBtn: document.getElementById('artifact-load-btn'),
  artifactCopyBtn: document.getElementById('artifact-copy-btn'),
  artifactDlBtn: document.getElementById('artifact-dl-btn'),
  artifactContent: document.getElementById('artifact-content'),
  jsonContent: document.getElementById('json-content'),
  jsonCopyBtn: document.getElementById('json-copy-btn'),
  outputPane: document.querySelector('.output-pane'),
  staleNote: document.getElementById('stale-note'),
};

let worker = null;
// the model text the result on screen belongs to (null before the first one)
let shownFor = null;

// Replace the model text, as typing would.
function setModel(text) {
  els.editor.value = text;
  updateStale();
}

// Mark the result as out of date while the editor holds other text than it was
// computed from.
function updateStale() {
  const stale = shownFor !== null && els.editor.value !== shownFor;
  els.outputPane.classList.toggle('stale', stale);
  els.staleNote.hidden = !stale;
  updateIisLinks();
}
let ready = false;
let busy = false;
let reqId = 0;
let pending = new Map();
let lastSolve = null;
let lastArtifact = null; // { text, filename, loadableFormat }

// Theme setup
function initTheme() {
  const saved = localStorage.getItem('feasible-theme');
  const dark = saved ? saved === 'dark' : window.matchMedia('(prefers-color-scheme: dark)').matches;
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
}
els.themeToggle.addEventListener('click', () => {
  const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = next;
  localStorage.setItem('feasible-theme', next);
});
initTheme();

// Worker lifecycle
function spawnWorker() {
  if (worker) {
    worker.terminate();
  }
  ready = false;
  setBusy(false);
  els.versionPill.textContent = 'loading wasm…';
  worker = new Worker('worker.js');
  worker.onmessage = (event) => {
    const msg = event.data;
    if (msg.type === 'ready') {
      ready = true;
      els.versionPill.textContent = `v${msg.version} · wasm32`;
      updateButtons();
      return;
    }
    if (msg.type === 'error') {
      els.versionPill.textContent = 'wasm error';
      setStatus('err', 'Load Error', '', msg.error);
      return;
    }
    if (msg.type === 'result') {
      const entry = pending.get(msg.id);
      if (entry) {
        pending.delete(msg.id);
        if (entry.model !== undefined) {
          shownFor = entry.model;
          updateStale();
        }
        entry.resolve(msg);
      }
    }
  };
  worker.onerror = (err) => {
    setBusy(false);
    setStatus('err', 'Worker Error', '', err.message || String(err));
  };
}

function sendWorker(type, payload) {
  return new Promise((resolve) => {
    const id = ++reqId;
    // a request on the model records which text its result will belong to
    pending.set(id, { resolve, model: payload && typeof payload.model === 'string' ? payload.model : undefined });
    worker.postMessage({ id, type, payload });
  });
}

function updateButtons() {
  const disabled = !ready || busy;
  els.solveBtn.disabled = disabled;
  els.iisBtn.disabled = disabled;
  els.exactBtn.disabled = disabled;
  els.convertBtn.disabled = disabled;
  els.stopBtn.hidden = !busy;
}

function setBusy(state, label) {
  busy = state;
  updateButtons();
  if (state && label) {
    setStatus('warn', label, '', 'Running in WebAssembly Web Worker…');
  }
}

els.stopBtn.addEventListener('click', () => {
  pending.clear();
  spawnWorker();
  setStatus('warn', 'Cancelled', '', 'Worker terminated and restarted.');
});

// Tabs
function selectTab(name) {
  els.tabs.forEach((t) => t.classList.toggle('active', t.dataset.tab === name));
  els.panels.forEach((p) => p.classList.toggle('active', p.id === `panel-${name}`));
}
els.tabs.forEach((t) => t.addEventListener('click', () => selectTab(t.dataset.tab)));

// Presets & URL hash sharing
function initPresets() {
  for (const p of PRESETS) {
    const opt = document.createElement('option');
    opt.value = p.id;
    opt.textContent = p.label;
    els.presetSelect.appendChild(opt);
  }
  const fromHash = loadFromHash();
  if (!fromHash) {
    loadPreset(PRESETS[0].id);
  }
}

function loadPreset(id) {
  const p = PRESETS.find((x) => x.id === id) || PRESETS[0];
  els.presetSelect.value = p.id;
  setModel(p.model);
  els.formatSelect.value = 'auto';
}

els.presetSelect.addEventListener('change', () => loadPreset(els.presetSelect.value));

function loadFromHash() {
  const hash = window.location.hash;
  if (!hash.startsWith('#m=')) return false;
  try {
    const b64 = hash.slice(3).replace(/-/g, '+').replace(/_/g, '/');
    const bin = atob(b64);
    const bytes = Uint8Array.from(bin, (c) => c.charCodeAt(0));
    setModel(new TextDecoder().decode(bytes));
    els.formatSelect.value = 'auto';
    return true;
  } catch (_) {
    return false;
  }
}

els.shareBtn.addEventListener('click', async () => {
  const bytes = new TextEncoder().encode(els.editor.value);
  let bin = '';
  bytes.forEach((b) => { bin += String.fromCharCode(b); });
  const b64 = btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  const url = `${window.location.origin}${window.location.pathname}#m=${b64}`;
  window.history.replaceState(null, '', `#m=${b64}`);
  try {
    await navigator.clipboard.writeText(url);
    flashButton(els.shareBtn, 'Copied!');
  } catch (_) {
    flashButton(els.shareBtn, 'URL updated');
  }
});

function flashButton(btn, label) {
  const orig = btn.textContent;
  btn.textContent = label;
  setTimeout(() => { btn.textContent = orig; }, 1400);
}

// File upload & drag-and-drop (including .gz via WASM!)
async function handleFile(file) {
  if (busy) return;
  const buf = await file.arrayBuffer();
  const bytes = new Uint8Array(buf);
  const isGz = bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
  if (isGz) {
    if (!ready) return;
    setBusy(true, 'Decompressing…');
    const { result } = await sendWorker('decompress_gz', bytes);
    setBusy(false);
    if (!result.ok) {
      setStatus('err', 'Decompress Error', '', result.error);
      return;
    }
    setModel(result.text);
  } else {
    setModel(new TextDecoder().decode(bytes));
  }
  const lower = file.name.toLowerCase();
  if (lower.endsWith('.lp') || lower.endsWith('.lp.gz')) {
    els.formatSelect.value = 'lp';
  } else if (lower.endsWith('.mps') || lower.endsWith('.mps.gz')) {
    els.formatSelect.value = 'mps';
  } else {
    els.formatSelect.value = 'auto';
  }
  setStatus('idle', 'Loaded', '', `${file.name} (${(file.size / 1024).toFixed(1)} KiB)`);
}

els.fileInput.addEventListener('change', (e) => {
  if (e.target.files && e.target.files[0]) {
    handleFile(e.target.files[0]);
    e.target.value = '';
  }
});

els.dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  els.dropZone.classList.add('drag-over');
});
els.dropZone.addEventListener('dragleave', () => els.dropZone.classList.remove('drag-over'));
els.dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  els.dropZone.classList.remove('drag-over');
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    handleFile(e.dataTransfer.files[0]);
  }
});

// Editor ergonomics
els.editor.addEventListener('input', updateStale);

els.editor.addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
    e.preventDefault();
    if (!els.solveBtn.disabled) runSolve();
  } else if (e.key === 'Tab') {
    e.preventDefault();
    const s = els.editor.selectionStart;
    const end = els.editor.selectionEnd;
    setModel(els.editor.value.slice(0, s) + '  ' + els.editor.value.slice(end));
    els.editor.selectionStart = els.editor.selectionEnd = s + 2;
  }
});

// Formatting helpers
function fmtNum(v, sig = 10) {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  if (Object.is(v, -0) || v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 1e-4 && a < 1e12) {
    return Number(v.toPrecision(sig)).toString();
  }
  return v.toExponential(6);
}

function fmtTime(ms) {
  if (ms < 1) return `${ms.toFixed(2)} ms`;
  if (ms < 1000) return `${ms.toFixed(1)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}

function fmtBounds(lb, ub) {
  const l = lb === null ? '-∞' : fmtNum(lb, 6);
  const u = ub === null ? '+∞' : fmtNum(ub, 6);
  return `[${l}, ${u}]`;
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function setStatus(kind, badge, objective, meta, extraHtml = '') {
  els.statusCard.className = `status-card status-${kind}`;
  els.statusBadge.textContent = badge;
  els.statusObjective.textContent = objective;
  els.statusMeta.textContent = meta;
  if (extraHtml) {
    els.statusExtra.innerHTML = extraHtml;
    els.statusExtra.hidden = false;
  } else {
    els.statusExtra.innerHTML = '';
    els.statusExtra.hidden = true;
  }
}

function commonOptions() {
  const rawGap = els.optGap.value.trim();
  const gap = rawGap === '' ? NaN : Number(rawGap);
  return {
    model: els.editor.value,
    format: els.formatSelect.value,
    relax: els.optRelax.checked,
    presolve: els.optPresolve.checked,
    method: els.optMethod.value,
    mip_gap: Number.isFinite(gap) && gap >= 0 ? gap : 1e-6,
  };
}

function renderInfo(info) {
  if (!info) return;
  const rt = info.row_types || {};
  const rowSummary = [
    rt.eq ? `${rt.eq} =` : null,
    rt.le ? `${rt.le} ≤` : null,
    rt.ge ? `${rt.ge} ≥` : null,
    rt.ranged ? `${rt.ranged} ranged` : null,
    rt.free ? `${rt.free} free` : null,
  ].filter(Boolean).join(' · ') || 'none';

  const rng = (pair) => pair ? `[${pair[0].toExponential(1)}, ${pair[1].toExponential(1)}]` : '—';
  const r = info.ranges || {};

  els.infoContent.className = 'scroll-area';
  els.infoContent.innerHTML = `
    <div class="info-grid">
      <div class="info-box"><div class="info-label">Type</div><div class="info-val">${escapeHtml(info.kind)} (${escapeHtml(info.sense)})</div></div>
      <div class="info-box"><div class="info-label">Variables</div><div class="info-val">${info.num_vars}</div></div>
      <div class="info-box"><div class="info-label">Constraints</div><div class="info-val">${info.num_constrs}</div></div>
      <div class="info-box"><div class="info-label">Non-zeros</div><div class="info-val">${info.num_nonzeros}</div></div>
      <div class="info-box"><div class="info-label">Binary / Integer</div><div class="info-val">${info.num_binary} / ${info.num_integer}</div></div>
      <div class="info-box"><div class="info-label">Quad / QCP / Ind / SOS</div><div class="info-val">${info.num_quad_nonzeros} / ${info.num_quad_constrs || 0} / ${info.num_indicators || 0} / ${info.num_sos || 0}</div></div>
    </div>
    <table>
      <thead><tr><th>Property</th><th>Details</th></tr></thead>
      <tbody>
        <tr><td>Name</td><td>${escapeHtml(info.name)}</td></tr>
        <tr><td>Row types</td><td>${escapeHtml(rowSummary)}</td></tr>
        <tr><td>Matrix range</td><td>${rng(r.matrix)}</td></tr>
        <tr><td>Objective range</td><td>${rng(r.costs)}</td></tr>
        <tr><td>Bounds range</td><td>${rng(r.bounds)}</td></tr>
        <tr><td>RHS range</td><td>${rng(r.rhs)}</td></tr>
      </tbody>
    </table>
  `;
}

function renderSolutionTable() {
  if (!lastSolve || !lastSolve.variables) {
    els.solutionContent.className = 'scroll-area empty-state';
    els.solutionContent.textContent = 'No primal solution available.';
    els.violationsNote.textContent = '';
    return;
  }
  const q = els.varFilter.value.trim().toLowerCase();
  const showZeros = els.showZeros.checked;
  const isExact = lastSolve.variables.some((v) => v.value_exact !== undefined);
  const rows = lastSolve.variables.filter((v) => {
    if (q && !v.name.toLowerCase().includes(q)) return false;
    const isZero = isExact ? v.value_exact === '0' : Math.abs(v.value || 0) <= 1e-12;
    if (!showZeros && isZero) return false;
    return true;
  });

  if (lastSolve.violations) {
    const bv = lastSolve.violations.bound.toExponential(1);
    const cv = lastSolve.violations.constraint.toExponential(1);
    const iv = lastSolve.violations.integrality !== undefined ? ` · int ${lastSolve.violations.integrality.toExponential(1)}` : '';
    const dv = lastSolve.violations.dual !== undefined ? ` · dual ${lastSolve.violations.dual.toExponential(1)}` : '';
    els.violationsNote.textContent = `max viol: bound ${bv} · row ${cv}${iv}${dv}`;
  } else {
    els.violationsNote.textContent = isExact ? 'exact rational verification passed' : '';
  }

  if (rows.length === 0) {
    els.solutionContent.className = 'scroll-area empty-state';
    els.solutionContent.textContent = 'No matching non-zero variables (toggle "Show zeros" to see all).';
    return;
  }

  const head = isExact
    ? '<tr><th>Variable</th><th class="num">Exact</th><th class="num">Float</th><th>Bounds</th></tr>'
    : '<tr><th>Variable</th><th class="num">Value</th><th>Type</th><th>Bounds</th><th class="num">Reduced Cost</th></tr>';

  const body = rows.map((v) => {
    if (isExact) {
      return `<tr><td>${escapeHtml(v.name)}</td><td class="num">${escapeHtml(v.value_exact)}</td><td class="num">${fmtNum(v.value)}</td><td>${fmtBounds(v.lb, v.ub)}</td></tr>`;
    }
    return `<tr><td>${escapeHtml(v.name)}</td><td class="num">${fmtNum(v.value)}</td><td><span class="tag">${escapeHtml(v.kind)}</span></td><td>${fmtBounds(v.lb, v.ub)}</td><td class="num">${fmtNum(v.reduced_cost, 6)}</td></tr>`;
  }).join('');

  els.solutionContent.className = 'scroll-area';
  els.solutionContent.innerHTML = `<table><thead>${head}</thead><tbody>${body}</tbody></table>`;
}

els.varFilter.addEventListener('input', renderSolutionTable);
els.showZeros.addEventListener('change', renderSolutionTable);

function renderDuals(duals, sensitivity) {
  if ((!duals || duals.length === 0) && !sensitivity) {
    els.dualsContent.className = 'scroll-area empty-state';
    els.dualsContent.textContent = 'Dual values (shadow prices) and LP sensitivity intervals are available for continuous LPs and LP relaxations.';
    return;
  }
  const parts = [];
  if (duals && duals.length > 0) {
    const body = duals.map((d) => `<tr><td>${escapeHtml(d.name)}</td><td class="num">${fmtNum(d.dual)}</td></tr>`).join('');
    parts.push(`<table><thead><tr><th>Constraint</th><th class="num">Shadow Price (Dual)</th></tr></thead><tbody>${body}</tbody></table>`);
  }
  if (sensitivity) {
    const objRows = (sensitivity.obj_ranges || [])
      .map((r) => `<tr><td>${escapeHtml(r.name)}</td><td class="num">${fmtNum(r.obj)}</td><td>${fmtBounds(r.down, r.up)}</td></tr>`)
      .join('');
    const rowRows = (sensitivity.constr_ranges || [])
      .map((r) => `<tr><td>${escapeHtml(r.name)}</td><td>${fmtBounds(r.down, r.up)}</td></tr>`)
      .join('');
    parts.push(`<table><thead><tr><th>Variable</th><th class="num">Obj Coef</th><th>Allowable Obj Interval</th></tr></thead><tbody>${objRows}</tbody></table>`);
    parts.push(`<table><thead><tr><th>Constraint</th><th>Allowable RHS Interval</th></tr></thead><tbody>${rowRows}</tbody></table>`);
  }
  els.dualsContent.className = 'scroll-area';
  els.dualsContent.innerHTML = parts.join('');
}

let iisModel = null;
function updateIisLinks() {
  for (const button of els.iisContent.querySelectorAll('button')) {
    button.disabled = els.editor.value !== iisModel;
  }
}

function renderIis(res, model) {
  iisModel = model;
  if (!res.infeasible) {
    els.iisContent.className = 'scroll-area empty-state';
    els.iisContent.innerHTML = '<strong>Model is feasible</strong> — no conflicting subset of constraints exists.';
    return;
  }
  const lines = iisLines(model, res.detected_format);
  const items = (res.members || []).map((m) => `
    <li class="iis-item">
      <span class="tag">${escapeHtml(m.kind)}</span>
      <span class="iis-name">${escapeHtml(m.name)}</span>
      <span>${escapeHtml(m.expr)}</span>
    </li>
  `).join('');
  const note = res.has_integers ? '<p class="muted padded">(with integrality constraints)</p>' : '';
  els.iisContent.className = 'scroll-area';
  els.iisContent.innerHTML = `<ul class="iis-list">${items}</ul>${note}`;
  els.iisContent.querySelectorAll('.iis-item').forEach((item, i) => {
    const member = res.members[i];
    const range = lines.get(member.kind + ':' + member.name);
    if (!range) return;
    const button = document.createElement('button');
    button.className = 'btn btn-sm';
    button.textContent = 'Line ' + range.line;
    button.addEventListener('click', () => {
      if (els.editor.value !== model) return;
      els.editor.focus();
      els.editor.setSelectionRange(range.start, range.end);
      const height = parseFloat(getComputedStyle(els.editor).lineHeight);
      els.editor.scrollTop = (range.line - 1) * height - els.editor.clientHeight / 2;
    });
    item.prepend(button);
  });
  updateIisLinks();
}

function showArtifact(title, text, filename, loadableFormat = null, isVipr = false) {
  lastArtifact = { text, filename, loadableFormat, isVipr };
  els.artifactTitle.textContent = title;
  els.artifactContent.textContent = text;
  els.artifactCopyBtn.hidden = false;
  els.artifactDlBtn.hidden = false;
  els.artifactLoadBtn.hidden = !loadableFormat;
  els.artifactVerifyBtn.hidden = !isVipr;
}

els.artifactVerifyBtn.addEventListener('click', async () => {
  if (!lastArtifact || !lastArtifact.isVipr || busy) return;
  setBusy(true, 'Verifying VIPR…');
  const { result, elapsed_ms } = await sendWorker('dispatch', { action: 'verify', vipr: lastArtifact.text });
  setBusy(false);
  els.jsonContent.textContent = JSON.stringify(result, null, 2);
  if (!result.ok) {
    setStatus('err', '✗ VIPR Invalid', '', result.error);
    return;
  }
  const boundInfo = result.infeasible
    ? 'infeasibility proof'
    : `bounds [${result.lower_bound || '-∞'}, ${result.upper_bound || '+∞'}]`;
  setStatus('ok', '✓ VIPR Verified', boundInfo, `VIPR ${result.version} · ${result.derivations} derivations · ${fmtTime(elapsed_ms)}`);
});

els.artifactCopyBtn.addEventListener('click', async () => {
  if (!lastArtifact) return;
  await navigator.clipboard.writeText(lastArtifact.text);
  flashButton(els.artifactCopyBtn, 'Copied!');
});

els.artifactLoadBtn.addEventListener('click', () => {
  if (!lastArtifact) return;
  setModel(lastArtifact.text);
  els.formatSelect.value = lastArtifact.loadableFormat || 'auto';
  flashButton(els.artifactLoadBtn, 'Loaded!');
});

els.artifactDlBtn.addEventListener('click', () => {
  if (!lastArtifact) return;
  const blob = new Blob([lastArtifact.text], { type: 'text/plain;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = lastArtifact.filename;
  a.click();
  URL.revokeObjectURL(a.href);
});

els.jsonCopyBtn.addEventListener('click', async () => {
  await navigator.clipboard.writeText(els.jsonContent.textContent);
  flashButton(els.jsonCopyBtn, 'Copied!');
});

// Actions
async function runSolve() {
  setBusy(true, 'Solving…');
  const req = { action: 'solve', ...commonOptions(), sensitivity: els.optSens.checked, certificate: els.optCert.checked };
  const { result, elapsed_ms } = await sendWorker('dispatch', req);
  setBusy(false);
  els.jsonContent.textContent = JSON.stringify(result, null, 2);

  if (!result.ok) {
    setStatus('err', 'Error', '', result.error);
    return;
  }

  lastSolve = result;
  renderInfo(result.info);
  renderSolutionTable();
  renderDuals(result.duals, result.sensitivity);

  const info = result.info;
  const summary = `${info.kind} · ${info.num_constrs} rows × ${info.num_vars} vars · ${fmtTime(elapsed_ms)}`;
  const statsParts = [summary];
  if (result.iterations !== undefined) statsParts.push(`${result.iterations} iters`);
  if (result.nodes > 0) statsParts.push(`${result.nodes} nodes`);
  if (result.certified_bound !== undefined && result.certified_bound !== null) {
    statsParts.push(`certified bound ${fmtNum(result.certified_bound)}`);
  }

  if (result.status === 'optimal') {
    setStatus('ok', '✓ Optimal', fmtNum(result.objective, 12), statsParts.join(' · '));
  } else if (result.status === 'infeasible') {
    setStatus(
      'err',
      '✗ Infeasible',
      '',
      statsParts.join(' · '),
      '<button id="quick-iis-btn" class="btn btn-sm">Explain why infeasible (IIS)</button>',
    );
    document.getElementById('quick-iis-btn')?.addEventListener('click', runIis);
  } else if (result.status === 'unbounded') {
    setStatus('err', '✗ Unbounded', '', statsParts.join(' · '));
  } else {
    setStatus('warn', `● ${result.status}`, result.objective !== undefined ? fmtNum(result.objective, 12) : '', statsParts.join(' · '));
  }

  if (result.certificate) {
    const c = result.certificate;
    showArtifact(
      `VIPR certificate (${c.derivations} derivations · ${c.nodes} nodes · ${c.exact_lps} exact LPs)`,
      c.text,
      `${info.name || 'model'}.vipr`,
      null,
      true,
    );
    selectTab('artifact');
  } else {
    selectTab('solution');
  }
}

async function runExact() {
  setBusy(true, 'Solving Exact…');
  const req = { action: 'exact', ...commonOptions() };
  const { result, elapsed_ms } = await sendWorker('dispatch', req);
  setBusy(false);
  els.jsonContent.textContent = JSON.stringify(result, null, 2);

  if (!result.ok) {
    setStatus('err', 'Exact Error', '', result.error);
    return;
  }

  lastSolve = result;
  renderInfo(result.info);
  renderSolutionTable();
  renderDuals(null);

  const st = result.exact_stats;
  const metaParts = [`Exact rational · ${fmtTime(elapsed_ms)}`];
  if (st) metaParts.push(`${st.refinement_rounds} rounds · ${st.float_solves} float solves`);
  if (result.certificate_note) metaParts.push(result.certificate_note);

  if (result.status === 'optimal') {
    const objLabel = `${result.objective_exact}  (≈ ${fmtNum(result.objective, 10)})`;
    setStatus('ok', '✓ Exact Optimal', objLabel, metaParts.join(' · '));
  } else if (result.status === 'infeasible') {
    setStatus('err', '✗ Exact Infeasible', '', metaParts.join(' · '));
  } else if (result.status === 'unbounded') {
    setStatus('err', '✗ Exact Unbounded', '', metaParts.join(' · '));
  } else {
    setStatus('warn', result.status, '', metaParts.join(' · '));
  }
  selectTab('solution');
}

async function runIis() {
  setBusy(true, 'Computing IIS…');
  const req = { action: 'iis', model: els.editor.value, format: els.formatSelect.value, relax: els.optRelax.checked };
  const { result, elapsed_ms } = await sendWorker('dispatch', req);
  setBusy(false);
  els.jsonContent.textContent = JSON.stringify(result, null, 2);

  if (!result.ok) {
    setStatus('err', 'IIS Error', '', result.error);
    return;
  }

  renderInfo(result.info);
  renderIis(result, req.model);
  if (!result.infeasible) {
    setStatus('ok', '✓ Feasible', '', `No IIS — model is feasible (${fmtTime(elapsed_ms)})`);
  } else {
    const n = result.members.length;
    const min = result.minimal ? 'proven minimal' : 'not proven minimal';
    setStatus('err', `✗ IIS: ${n} conflicting ${n === 1 ? 'member' : 'members'}`, '', `${min} · ${fmtTime(elapsed_ms)}`);
  }
  selectTab('iis');
}

async function runConvert() {
  setBusy(true, 'Converting…');
  const req = { action: 'convert', model: els.editor.value, format: els.formatSelect.value };
  const { result, elapsed_ms } = await sendWorker('dispatch', req);
  setBusy(false);
  els.jsonContent.textContent = JSON.stringify(result, null, 2);

  if (!result.ok) {
    setStatus('err', 'Convert Error', '', result.error);
    return;
  }

  renderInfo(result.info);
  const ext = result.output_format === 'lp' ? 'lp' : 'mps';
  const name = `${result.info.name || 'model'}.${ext}`;
  showArtifact(
    `Converted ${result.detected_format.toUpperCase()} → ${result.output_format.toUpperCase()} (${fmtTime(elapsed_ms)})`,
    result.text,
    name,
    result.output_format,
  );
  setStatus('ok', '✓ Converted', `${result.detected_format.toUpperCase()} → ${result.output_format.toUpperCase()}`, fmtTime(elapsed_ms));
  selectTab('artifact');
}

els.solveBtn.addEventListener('click', runSolve);
els.exactBtn.addEventListener('click', runExact);
els.iisBtn.addEventListener('click', runIis);
els.convertBtn.addEventListener('click', runConvert);

initPresets();
spawnWorker();
