import { createApp, keys, kbdHints, listNav, drawer, palette, toast, esc, rng } from '/kit/app.js';

const COLLATOR = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });

const STORE = {
  bootstrapped: false,
  metadata: {},
  team: [],
  runtime: {},
  corridors: [],
  samples: [],
  hazardWeights: {},
  zoneWeights: {},
  statuses: ['Pending', 'Dispatched', 'Resolved'],
  incidents: [],
  summary: {},
  studio: {
    sourceMode: 'sample',
    sampleKey: '01_alandi_highway_pothole.jpg',
    uploadedFile: null,
    corridor: 'Pune-Alandi Highway (Dehu Phata Corridor)',
    lat: 18.67582,
    lon: 73.89314,
    zone: 'National / State Highway',
    dt: 1.0,
    gpsLocked: false,
    conf: 0.25,
    tiledEnsemble: true,
    privacy: true,
    clahe: false,
    alpha: 0.8,
    beta: 0.2,
    weightsPath: 'models/best.pt',
    viewMode: 'curtain',
    splitPct: 52,
    busy: false,
    batchBusy: false,
    result: null,
    sampleCache: {},
    activeDefectIdx: 0,
  },
  mapTheme: 'dark',
};

function wireSortableTable(table) {
  if (!table) return;
  const tbody = table.tBodies[0];
  const statusEl = document.querySelector('#sortStatusLive');
  if (!tbody) return;

  function reorderRows(orderedRows) {
    for (const row of orderedRows) {
      if (typeof tbody.moveBefore === 'function') {
        tbody.moveBefore(row, null);
      } else {
        tbody.appendChild(row);
      }
    }
  }

  function sortByButton(button) {
    const th = button.closest('th');
    if (!th) return;
    const prevSort = th.getAttribute('aria-sort');
    const direction = prevSort === 'ascending' ? 'descending' : 'ascending';

    for (const cell of table.tHead.rows[0].cells) {
      cell.removeAttribute('aria-sort');
    }
    th.setAttribute('aria-sort', direction);

    const colIdx = th.cellIndex;
    const colType = th.dataset.type || 'text';
    const factor = direction === 'ascending' ? 1 : -1;

    const keyed = [...tbody.rows].map((row) => {
      const cell = row.cells[colIdx];
      const raw = cell?.dataset.value ?? cell?.textContent.trim() ?? '';
      return { row, val: colType === 'number' ? Number(raw) : String(raw) };
    });

    keyed.sort((a, b) =>
      factor * (colType === 'number' ? a.val - b.val : COLLATOR.compare(a.val, b.val))
    );

    const ordered = keyed.map((k) => k.row);
    const shouldAnimate =
      typeof table.startViewTransition === 'function' &&
      ordered.length <= 40 &&
      matchMedia('(prefers-reduced-motion: no-preference)').matches &&
      !document.documentElement.hasAttribute('data-still');

    if (shouldAnimate) {
      table.startViewTransition(() => reorderRows(ordered));
    } else {
      reorderRows(ordered);
    }

    const colLabel = button.querySelector('.sort-label')?.textContent.trim() || button.textContent.trim();
    if (statusEl) {
      statusEl.textContent = `Sorted by ${colLabel}, ${direction}, ${ordered.length} rows`;
    }
  }

  table.addEventListener('command', (event) => {
    if (event.command === '--sort' && event.source) {
      sortByButton(event.source);
    }
  });

  if (!('commandForElement' in HTMLButtonElement.prototype)) {
    for (const btn of table.tHead.querySelectorAll('button[command="--sort"]')) {
      btn.addEventListener('click', () => sortByButton(btn));
    }
  }
}

async function ensureBootstrap() {
  if (STORE.bootstrapped) return;
  const resp = await fetch('/api/bootstrap');
  if (!resp.ok) throw new Error(`Bootstrap failed (${resp.status})`);
  const data = await resp.json();
  Object.assign(STORE, {
    bootstrapped: true,
    metadata: data.metadata || {},
    team: data.team || [],
    runtime: data.runtime || {},
    corridors: data.corridors || [],
    samples: data.samples || [],
    hazardWeights: data.hazard_weights || {},
    zoneWeights: data.zone_weights || {},
    statuses: data.statuses || ['Pending', 'Dispatched', 'Resolved'],
    incidents: data.incidents || [],
    summary: data.summary || {},
  });
  const badgeEl = document.querySelector('#engineBadgeText');
  if (badgeEl && STORE.runtime.engine_badge) {
    badgeEl.textContent = STORE.runtime.engine_badge;
    badgeEl.title = STORE.runtime.engine_badge;
  }
}

function sevBadge(sev) {
  const s = String(sev || 'Moderate');
  if (s === 'Critical') return `<span class="badge-sev sev-critical"><span aria-hidden="true">●</span>Critical</span>`;
  if (s === 'Moderate') return `<span class="badge-sev sev-moderate"><span aria-hidden="true">▲</span>Moderate</span>`;
  return `<span class="badge-sev sev-low"><span aria-hidden="true">◆</span>Low</span>`;
}

function statusBadge(st) {
  const s = String(st || 'Pending');
  if (s === 'Resolved') return `<span class="badge-status st-resolved"><span aria-hidden="true">✓</span>Resolved</span>`;
  if (s === 'Dispatched') return `<span class="badge-status st-dispatched"><span aria-hidden="true">◐</span>Dispatched</span>`;
  return `<span class="badge-status st-pending"><span aria-hidden="true">○</span>Pending</span>`;
}

function classifyHpiLocal(score) {
  if (score >= 70.0) return { severity: 'Critical', sla: 'Immediate Dispatch (< 24 Hours)' };
  if (score >= 40.0) return { severity: 'Moderate', sla: 'Priority Repair (48 - 72 Hours)' };
  if (score > 0.0) return { severity: 'Low', sla: 'Routine Inspection (14 Days)' };
  return { severity: 'None', sla: 'No Action Required' };
}

function recomputeSceneClient(detections, dt, alpha, beta) {
  if (!detections || !detections.length) {
    return {
      scene_hpi: 0,
      severity: 'None',
      repair_sla: 'No Action Required',
      dominant_hazard: 'No Hazard Detected',
      hazard_count: 0,
      mean_confidence: 0,
      total_area_ratio: 0,
      breakdown: [],
    };
  }
  const n = detections.length;
  const ab = Math.max(alpha + beta, 1e-6);
  const aNorm = alpha / ab;
  const bNorm = beta / ab;
  const mult = Math.min(1.25, 1.0 + 0.06 * Math.max(0, n - 1));

  const breakdown = detections.map((det, idx) => {
    const wc = STORE.hazardWeights[det.hazard_type] ?? 0.72;
    const areaR = Math.max(0, Math.min(1, Number(det.area_ratio || 0.01)));
    const sArea = Math.min(1.0, Math.sqrt(areaR / 0.12));
    const conf = Math.max(0, Math.min(1, Number(det.confidence || 0.5)));
    const structTerm = 0.4375 * wc + 0.375 * sArea + 0.1875 * conf;
    const base = 100.0 * (aNorm * structTerm + bNorm * dt);
    const hpi = Math.min(100.0, Number((base * mult).toFixed(3)));
    const tier = classifyHpiLocal(hpi);
    return {
      id: idx + 1,
      det_idx: idx,
      hazard_type: det.hazard_type,
      confidence: conf,
      area_ratio: areaR,
      area_percent: Number((areaR * 100).toFixed(2)),
      type_weight: wc,
      area_factor: Number(sArea.toFixed(3)),
      zone_weight: Number(dt.toFixed(2)),
      alpha_norm: Number(aNorm.toFixed(2)),
      beta_norm: Number(bNorm.toFixed(2)),
      density_multiplier: Number(mult.toFixed(2)),
      hpi_score: hpi,
      severity: tier.severity,
      repair_sla: tier.sla,
      bbox: det.bbox,
    };
  });

  breakdown.sort((a, b) => b.hpi_score - a.hpi_score);
  breakdown.forEach((b, rank) => { b.rank = rank + 1; });
  const top = breakdown[0];
  const meanConf = detections.reduce((s, d) => s + Number(d.confidence || 0), 0) / n;
  const totArea = Math.min(1.0, detections.reduce((s, d) => s + Number(d.area_ratio || 0), 0));

  return {
    scene_hpi: top.hpi_score,
    severity: top.severity,
    repair_sla: top.repair_sla,
    dominant_hazard: top.hazard_type,
    hazard_count: n,
    mean_confidence: Number(meanConf.toFixed(3)),
    total_area_ratio: Number(totArea.toFixed(4)),
    breakdown,
  };
}

async function applyStatusUpdates(updates, labelText, onRefresh) {
  const resp = await fetch('/api/incidents/status', {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ updates }),
  });
  if (!resp.ok) {
    toast('Failed to update dispatch status');
    return;
  }
  const data = await resp.json();
  STORE.incidents = data.incidents;
  STORE.summary = data.summary;
  const previous = data.previous || {};
  (onRefresh || (() => app.refresh()))();
  toast(labelText, {
    undo: async () => {
      if (!Object.keys(previous).length) return;
      const undoResp = await fetch('/api/incidents/status', {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ updates: previous }),
      });
      if (undoResp.ok) {
        const uData = await undoResp.json();
        STORE.incidents = uData.incidents;
        STORE.summary = uData.summary;
        app.refresh();
        toast('Reverted status change');
      }
    },
  });
}

function buildHugeDataset(seed = 1) {
  const rand = rng(seed);
  const zones = Object.keys(STORE.zoneWeights);
  const hazards = ['Pothole', 'Alligator Crack', 'Longitudinal Crack', 'Transverse Crack', 'Structural Crack'];
  const corridors = STORE.corridors.length
    ? STORE.corridors.map((c) => c.name)
    : ['Pune-Alandi Highway Corridor'];
  const out = [];
  for (let i = 0; i < 10000; i++) {
    const hpi = Number((22 + rand.next() * 77.5).toFixed(3));
    const tier = classifyHpiLocal(hpi);
    const rSt = rand.next();
    const st = rSt < 0.58 ? 'Pending' : rSt < 0.82 ? 'Dispatched' : 'Resolved';
    out.push({
      incident_id: `RV-2026-${String(10000 + i)}`,
      timestamp: '2026-11-28 09:15:00',
      location_name: corridors[i % corridors.length],
      latitude: Number((18.595 + rand.next() * 0.11).toFixed(6)),
      longitude: Number((73.845 + rand.next() * 0.085).toFixed(6)),
      road_zone: zones[i % zones.length] || 'Urban Arterial Road',
      hazard_type: hazards[i % hazards.length],
      hazard_count: 1 + (i % 4),
      confidence: Number((0.62 + rand.next() * 0.36).toFixed(3)),
      area_ratio: Number((0.008 + rand.next() * 0.11).toFixed(4)),
      hpi_score: hpi,
      severity: tier.severity,
      repair_sla: tier.sla,
      privacy_redactions: i % 3,
      status: st,
    });
  }
  return out;
}

function renderStateFallback(state, headHtml) {
  if (state === 'error') {
    return `
      ${headHtml}
      <div class="surface state-box" role="alert">
        <h2>Corridor telemetry read failed</h2>
        <p class="muted">Local incident store did not respond in time. Copy the request token or retry the read.</p>
        <code class="mono">REQ-RV-2026-ERR-8501</code>
        <button type="button" class="btn primary" id="retryStateBtn">Retry corridor sync</button>
      </div>`;
  }
  if (state === 'denied') {
    return `
      ${headHtml}
      <div class="surface state-box">
        <h2>Municipal dispatch write restricted</h2>
        <p class="muted">Pune–Alandi PWD supervisor credentials are required to modify crew dispatch records. Contact the MITAOE Control Desk for operator clearance.</p>
      </div>`;
  }
  if (state === 'empty') {
    return `
      ${headHtml}
      <div class="surface state-box">
        <h2>No road distress incidents logged yet</h2>
        <p class="muted">Run an inspection frame in the Optical Studio to geo-tag the first road defect onto the Pune–Alandi corridor.</p>
        <a class="btn primary" href="#/studio">Open Optical Studio</a>
      </div>`;
  }
  if (state === 'done') {
    return `
      ${headHtml}
      <div class="surface state-box">
        <h2>All logged corridor defects are resolved</h2>
        <p class="muted">Zero pending &lt;24h or 48–72h SLA items remain in the Pune–Alandi queue.</p>
      </div>`;
  }
  return null;
}

function updateNavCurrent(path) {
  const rootSeg = path.startsWith('/queue')
    ? '/queue'
    : path.startsWith('/studio')
    ? '/studio'
    : path.startsWith('/system')
    ? '/system'
    : '/';
  for (const a of document.querySelectorAll('.primary-nav .nav-item')) {
    if (a.dataset.route === rootSeg) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  }
}

async function commandOverviewView(ctx) {
  await ensureBootstrap();
  updateNavCurrent(ctx.route.path);

  const headHtml = `
    <div class="view-head" data-region="head">
      <div>
        <h1>Corridor Command</h1>
        <p class="muted">Pune–Alandi municipal distress topology, chainage HPI profile, and immediate crew dispatch.</p>
      </div>
      <div class="view-actions">
        <a class="btn primary" href="#/studio">Inspect New Road Frame</a>
        <a class="btn subtle" href="/api/incidents/export.csv" download>Export CSV</a>
      </div>
    </div>`;

  if (ctx.state === 'loading') {
    return `
      <section data-states="default,loading,empty,done,error,denied,huge">
        ${headHtml}
        <div data-region="workspace" data-region-grow aria-busy="true">
          <div class="exception-banner"><div class="skeleton-line" style="width:65%"></div></div>
          <div class="north-star-strip">
            <div class="stat-cell"><div class="skeleton-line" style="width:70%"></div><div class="skeleton-line" style="width:45%;height:26px"></div><div class="seg-bar"></div></div>
            <div class="stat-cell"><div class="skeleton-line" style="width:70%"></div><div class="skeleton-line" style="width:40%;height:26px"></div></div>
            <div class="stat-cell"><div class="skeleton-line" style="width:70%"></div><div class="skeleton-line" style="width:40%;height:26px"></div></div>
            <div class="stat-cell"><div class="skeleton-line" style="width:70%"></div><div class="skeleton-line" style="width:40%;height:26px"></div></div>
          </div>
          <div class="surface chainage-instrument" style="min-height:146px">
            <div class="skeleton-line" style="width:38%;margin-bottom:16px"></div>
            <div class="skeleton-line" style="width:100%;height:76px"></div>
          </div>
          <div class="command-split">
            <div class="surface" style="height:480px"></div>
            <div class="surface" style="height:480px"></div>
          </div>
        </div>
      </section>`;
  }

  const fallback = renderStateFallback(ctx.state, headHtml);
  if (fallback) {
    ctx.onMount((root) => {
      root.querySelector('#retryStateBtn')?.addEventListener('click', () => app.setState('default'));
    });
    return `<section data-states="default,loading,empty,done,error,denied,huge">${fallback}</section>`;
  }

  const allIncidents = ctx.state === 'huge' ? buildHugeDataset(ctx.seed) : STORE.incidents;
  const sevFilter = ctx.query.sev || 'all';
  const filtered = allIncidents
    .filter((r) => sevFilter === 'all' || String(r.severity).toLowerCase() === sevFilter)
    .sort((a, b) => Number(b.hpi_score) - Number(a.hpi_score));

  const totalCount = allIncidents.length;
  const critCount = allIncidents.filter((r) => r.severity === 'Critical').length;
  const modCount = allIncidents.filter((r) => r.severity === 'Moderate').length;
  const lowCount = allIncidents.filter((r) => r.severity === 'Low').length;
  const pendingCrit = allIncidents
    .filter((r) => r.severity === 'Critical' && r.status === 'Pending')
    .sort((a, b) => Number(b.hpi_score) - Number(a.hpi_score));
  const meanHpi = totalCount
    ? allIncidents.reduce((s, r) => s + Number(r.hpi_score || 0), 0) / totalCount
    : 0;
  const corridorsCount = new Set(allIncidents.map((r) => r.location_name)).size;
  const redactionsSum = allIncidents.reduce((s, r) => s + Number(r.privacy_redactions || 0), 0);

  const topUrgent = pendingCrit[0];
  const activePeekId = ctx.query.inspect || (filtered[0]?.incident_id ?? '');

  const minLat = 18.590;
  const maxLat = 18.710;
  const chainPoints = allIncidents.slice(0, 120).map((r) => {
    const t = Math.max(0.03, Math.min(0.97, (Number(r.latitude) - minLat) / (maxLat - minLat)));
    const x = (t * 960 + 20).toFixed(1);
    const h = Math.max(8, (Number(r.hpi_score) / 100) * 66).toFixed(1);
    const y = (76 - Number(h)).toFixed(1);
    const fill = r.severity === 'Critical' ? 'var(--crit)' : r.severity === 'Moderate' ? 'var(--mod)' : 'var(--low)';
    return `<g class="chainage-node" data-chain-id="${esc(r.incident_id)}">
      <title>${esc(r.incident_id)} · ${esc(r.location_name)} · HPI ${Number(r.hpi_score).toFixed(3)}</title>
      <line x1="${x}" y1="76" x2="${x}" y2="${y}" stroke="${fill}" stroke-width="3" stroke-linecap="round"></line>
      <circle cx="${x}" cy="${y}" r="${r.incident_id === activePeekId ? '5.5' : '3.8'}" fill="${fill}"></circle>
    </g>`;
  }).join('');

  const visibleQueue = filtered.slice(0, 80);

  const html = `
  <section data-states="default,loading,empty,done,error,denied,huge">
    ${headHtml}

    <div data-region="workspace" data-region-grow>
    ${topUrgent ? `
    <div class="exception-banner" role="region" aria-label="Immediate SLA exception">
      <span class="exception-glyph" aria-hidden="true">●</span>
      <span>
        <strong>Immediate &lt;24h Dispatch Exception:</strong>
        ${esc(topUrgent.location_name)} — ${esc(topUrgent.hazard_type)} (HPI <span class="mono">${Number(topUrgent.hpi_score).toFixed(3)}</span>, ${pendingCrit.length} critical pending)
      </span>
      <button type="button" class="btn" id="dispatchTopUrgentBtn" data-id="${esc(topUrgent.incident_id)}">Dispatch Crew Now</button>
    </div>` : ''}

    <div class="north-star-strip">
      <div class="stat-cell">
        <span class="stat-label">Corridor Mean HPI &amp; Tier Split</span>
        <div class="stat-figure">
          <strong>${meanHpi.toFixed(3)}</strong>
          <span class="muted">/ 100 · ${critCount} Crit · ${modCount} Mod · ${lowCount} Low</span>
        </div>
        <div class="seg-bar" aria-hidden="true">
          <span class="seg-crit" style="flex:${Math.max(critCount, 0.2)}"></span>
          <span class="seg-mod" style="flex:${Math.max(modCount, 0.2)}"></span>
          <span class="seg-low" style="flex:${Math.max(lowCount, 0.2)}"></span>
        </div>
      </div>
      <div class="stat-cell">
        <span class="stat-label">Critical Pending (&lt;24h SLA)</span>
        <div class="stat-figure">
          <strong>${pendingCrit.length}</strong>
          <span class="muted">of ${critCount} critical</span>
        </div>
      </div>
      <div class="stat-cell">
        <span class="stat-label">Mapped Road Defects</span>
        <div class="stat-figure">
          <strong>${totalCount.toLocaleString()}</strong>
          <span class="muted">${corridorsCount} corridors</span>
        </div>
      </div>
      <div class="stat-cell">
        <span class="stat-label">Faces &amp; Plates Redacted</span>
        <div class="stat-figure">
          <strong>${redactionsSum.toLocaleString()}</strong>
          <span class="muted">OpenCV local shield</span>
        </div>
      </div>
    </div>

    <div class="surface chainage-instrument">
      <div class="instrument-head">
        <div>
          <h2>Pune–Alandi Northbound Chainage Risk Profile</h2>
        </div>
        <span class="muted mono toolbar-status" title="Threshold: HPI 70.0 (Critical <24h SLA)">Threshold: HPI 70.0 (Critical &lt;24h SLA)</span>
      </div>
      <svg class="chainage-svg" viewBox="0 0 1000 84" preserveAspectRatio="none" aria-hidden="true">
        <line x1="16" y1="76" x2="984" y2="76" stroke="var(--hairline)" stroke-width="1"></line>
        <line x1="16" y1="29.8" x2="984" y2="29.8" stroke="var(--crit)" stroke-dasharray="4 4" stroke-width="1" opacity="0.55"></line>
        ${chainPoints}
      </svg>
      <div class="chainage-axis mono">
        <span>0.0 km · Vishrantwadi (18.59°N)</span>
        <span>6.5 km · Dighi Chowk</span>
        <span>11.2 km · MITAOE / Alandi (18.67°N)</span>
        <span>16.0 km · Chakan SH-55 (18.70°N)</span>
      </div>
    </div>

    <div class="command-split">
      <div class="surface map-panel">
        <div class="panel-toolbar">
          <div class="segments" role="group" aria-label="Filter map severity">
            ${['all', 'critical', 'moderate', 'low'].map((s) => `
              <button type="button" class="seg-btn" data-sev="${s}" aria-pressed="${sevFilter === s}">
                ${s === 'all' ? 'All Tiers' : s[0].toUpperCase() + s.slice(1)}
              </button>`).join('')}
          </div>
          <div class="segments" role="group" aria-label="Map base layer">
            ${[
              ['dark', 'Dark Vector'],
              ['osm', 'Street OSM'],
              ['sat', 'Satellite'],
            ].map(([k, lbl]) => `
              <button type="button" class="seg-btn" data-map-mode="${k}" aria-pressed="${STORE.mapTheme === k}">${lbl}</button>
            `).join('')}
          </div>
          <div class="view-actions">
            <button type="button" class="btn icon-btn" id="mapZoomInBtn" aria-label="+ Zoom in map">+</button>
            <button type="button" class="btn icon-btn" id="mapZoomOutBtn" aria-label="− Zoom out map">−</button>
            <span class="muted" style="font-size:11px">© OpenStreetMap</span>
          </div>
        </div>
        <div id="corridorMap" class="corridor-map" data-map-style="${esc(STORE.mapTheme)}"></div>
      </div>

      <div class="surface queue-panel">
        <div class="panel-toolbar">
          <h2>Priority Exception Queue</h2>
          <span class="muted mono toolbar-status" title="${filtered.length.toLocaleString()} items · j/k + Enter">${filtered.length.toLocaleString()} items · j/k + Enter</span>
        </div>
        <div class="queue-scroll" id="overviewQueueList" role="listbox" aria-label="Priority incidents">
          ${visibleQueue.length ? visibleQueue.map((r) => `
            <div class="queue-row" role="option" data-row data-id="${esc(r.incident_id)}" ${r.incident_id === activePeekId ? 'data-current="true"' : ''}>
              <div style="min-width:0">
                <div class="queue-row-title">${esc(r.location_name)}</div>
                <div class="queue-row-sub">
                  <span>${esc(r.hazard_type)}</span>
                  <span>·</span>
                  <span class="mono">${esc(r.incident_id)}</span>
                </div>
              </div>
              <div class="queue-row-right">
                ${sevBadge(r.severity)}
                <span class="mono" style="font-size:12px">HPI ${Number(r.hpi_score).toFixed(3)}</span>
              </div>
            </div>
          `).join('') : `<div class="state-box"><p class="muted">No incidents match the selected tier filter.</p></div>`}
        </div>
        <div id="overviewPeek" class="peek-drawer"></div>
      </div>
    </div>
    </div>
  </section>`;

  ctx.onMount((root) => {
    let mapInstance = null;
    const markersById = new Map();
    const peekEl = root.querySelector('#overviewPeek');
    const peekDrawer = drawer(peekEl, { modal: false, returnFocus: false });

    function renderPeek(id) {
      const rec = allIncidents.find((x) => String(x.incident_id) === String(id));
      if (!rec) {
        peekDrawer.close();
        return;
      }
      peekEl.innerHTML = `
        <div class="peek-head">
          <div style="min-width:0">
            <span class="muted"><span class="mono">${esc(rec.incident_id)}</span> · ${esc(rec.road_zone)}</span>
            <h3>${esc(rec.location_name)}</h3>
          </div>
          ${statusBadge(rec.status)}
        </div>
        <div class="kv-grid">
          <div class="kv-item"><span>Defect &amp; HPI</span><strong class="mono" title="${esc(rec.hazard_type)} · ${Number(rec.hpi_score).toFixed(3)}">${esc(rec.hazard_type)} · ${Number(rec.hpi_score).toFixed(3)}</strong></div>
          <div class="kv-item"><span>Target SLA</span><strong title="${esc(rec.repair_sla)}">${esc(rec.repair_sla)}</strong></div>
          <div class="kv-item"><span>Coordinates</span><strong class="mono" title="${Number(rec.latitude).toFixed(6)}, ${Number(rec.longitude).toFixed(6)}">${Number(rec.latitude).toFixed(6)}, ${Number(rec.longitude).toFixed(6)}</strong></div>
          <div class="kv-item"><span>Confidence &amp; Footprint</span><strong class="mono" title="${(Number(rec.confidence) * 100).toFixed(1)}% · ${(Number(rec.area_ratio) * 100).toFixed(2)}%">${(Number(rec.confidence) * 100).toFixed(1)}% · ${(Number(rec.area_ratio) * 100).toFixed(2)}%</strong></div>
        </div>
        <div class="view-actions">
          <button type="button" class="btn primary" data-quick-status="Dispatched" ${rec.status === 'Dispatched' ? 'disabled' : ''}>Dispatch Crew</button>
          <button type="button" class="btn subtle" data-quick-status="Resolved" ${rec.status === 'Resolved' ? 'disabled' : ''}>Mark Resolved</button>
          <button type="button" class="btn ghost" id="copyCoordBtn" aria-label="Copy GPS coordinates">Copy GPS</button>
        </div>
      `;
      if (!peekDrawer.isOpen) peekDrawer.open();

      peekEl.querySelectorAll('[data-quick-status]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const nextSt = btn.dataset.quickStatus;
          applyStatusUpdates({ [rec.incident_id]: nextSt }, `${rec.incident_id} marked ${nextSt}`, () => ctx.refresh());
        });
      });
      peekEl.querySelector('#copyCoordBtn')?.addEventListener('click', () => {
        navigator.clipboard?.writeText(`${Number(rec.latitude).toFixed(6)}, ${Number(rec.longitude).toFixed(6)}`);
        toast(`Copied ${rec.incident_id} coordinates`);
      });
    }

    const mapEl = root.querySelector('#corridorMap');
    if (mapEl && globalThis.L) {
      mapInstance = globalThis.L.map(mapEl, { zoomControl: false, attributionControl: false }).setView([18.668, 73.886], 12);
      const tileUrl = STORE.mapTheme === 'sat'
        ? 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'
        : 'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png';
      globalThis.L.tileLayer(tileUrl, { maxZoom: 18 }).addTo(mapInstance);
      root.querySelector('#mapZoomInBtn')?.addEventListener('click', () => mapInstance?.zoomIn());
      root.querySelector('#mapZoomOutBtn')?.addEventListener('click', () => mapInstance?.zoomOut());

      filtered.slice(0, 200).forEach((r) => {
        const lat = Number(r.latitude);
        const lon = Number(r.longitude);
        if (Number.isNaN(lat) || Number.isNaN(lon)) return;
        const col = r.severity === 'Critical' ? '#ef4444' : r.severity === 'Moderate' ? '#f59e0b' : '#10b981';
        const marker = globalThis.L.circleMarker([lat, lon], {
          radius: Math.max(6, Math.min(13, Number(r.hpi_score) / 8.5)),
          color: col,
          weight: 2,
          fillColor: col,
          fillOpacity: 0.42,
        }).addTo(mapInstance);
        marker.bindTooltip(`${r.incident_id} · ${r.hazard_type} · HPI ${Number(r.hpi_score).toFixed(2)}`);
        marker.on('click', () => selectIncident(r.incident_id, true));
        markersById.set(String(r.incident_id), marker);
      });
      setTimeout(() => mapInstance?.invalidateSize(), 60);
    }

    function selectIncident(id, pan = true) {
      renderPeek(id);
      const rec = allIncidents.find((x) => String(x.incident_id) === String(id));
      if (pan && rec && mapInstance) {
        mapInstance.panTo([Number(rec.latitude), Number(rec.longitude)], { animate: true });
        markersById.get(String(id))?.openTooltip();
      }
    }

    if (activePeekId) renderPeek(activePeekId);

    const qList = root.querySelector('#overviewQueueList');
    const nav = qList ? listNav(qList, {
      multi: false,
      onOpen: (id) => selectIncident(id, true),
    }) : null;

    root.querySelectorAll('[data-sev]').forEach((b) => {
      b.addEventListener('click', () => ctx.setQuery({ sev: b.dataset.sev === 'all' ? '' : b.dataset.sev }));
    });
    root.querySelectorAll('[data-map-mode]').forEach((b) => {
      b.addEventListener('click', () => {
        STORE.mapTheme = b.dataset.mapMode;
        ctx.refresh();
      });
    });
    root.querySelectorAll('[data-chain-id]').forEach((node) => {
      node.addEventListener('click', () => {
        const id = node.dataset.chainId;
        nav?.focus(id);
        selectIncident(id, true);
      });
    });
    root.querySelector('#dispatchTopUrgentBtn')?.addEventListener('click', (e) => {
      const id = e.currentTarget.dataset.id;
      applyStatusUpdates({ [id]: 'Dispatched' }, `Dispatched emergency crew to ${id}`, () => ctx.refresh());
    });

    return () => {
      nav?.destroy();
      peekDrawer.destroy();
      mapInstance?.remove();
    };
  });

  return html;
}

async function runStudioInspection(onDone, overrideSampleKey = null) {
  const s = STORE.studio;
  s.busy = true;
  if (onDone) app.refresh();
  try {
    const fd = new FormData();
    const targetSample = overrideSampleKey || s.sampleKey;
    if (!overrideSampleKey && s.sourceMode === 'upload' && s.uploadedFile) {
      fd.append('image', s.uploadedFile);
    } else {
      fd.append('sample_key', targetSample);
    }
    fd.append('weights_path', s.weightsPath);
    fd.append('conf_threshold', String(s.conf));
    fd.append('tiled_ensemble', String(s.tiledEnsemble));
    fd.append('enable_privacy', String(s.privacy));
    fd.append('enable_clahe', String(s.clahe));
    fd.append('road_zone', s.zone);
    fd.append('traffic_density', String(s.dt));
    fd.append('alpha', String(s.alpha));
    fd.append('beta', String(s.beta));

    const resp = await fetch('/api/inspect', { method: 'POST', body: fd });
    if (!resp.ok) throw new Error(`Inspection failed (${resp.status})`);
    const res = await resp.json();
    s.result = res;
    s.activeDefectIdx = 0;
    if (!overrideSampleKey && s.sourceMode === 'sample') {
      s.sampleCache[targetSample] = res;
    } else if (overrideSampleKey) {
      s.sampleCache[overrideSampleKey] = res;
    }
    if (res.exif_gps) {
      s.lat = res.exif_gps.lat;
      s.lon = res.exif_gps.lon;
      s.gpsLocked = true;
    }
    const badgeEl = document.querySelector('#engineBadgeText');
    if (badgeEl && res.engine_badge) {
      badgeEl.textContent = res.engine_badge;
      badgeEl.title = res.engine_badge;
    }
  } catch (err) {
    toast(String(err.message || err));
  } finally {
    s.busy = false;
    if (onDone) app.refresh();
  }
}

async function runBatchScanAllSamples(onDone) {
  const s = STORE.studio;
  s.batchBusy = true;
  if (onDone) app.refresh();
  try {
    for (const sc of STORE.samples) {
      const fd = new FormData();
      fd.append('sample_key', sc.key);
      fd.append('weights_path', s.weightsPath);
      fd.append('conf_threshold', String(s.conf));
      fd.append('tiled_ensemble', String(s.tiledEnsemble));
      fd.append('enable_privacy', String(s.privacy));
      fd.append('enable_clahe', String(s.clahe));
      const cp = STORE.corridors.find((c) => c.name === sc.corridor);
      fd.append('road_zone', cp?.zone || s.zone);
      fd.append('traffic_density', String(cp?.dt || s.dt));
      fd.append('alpha', String(s.alpha));
      fd.append('beta', String(s.beta));
      const resp = await fetch('/api/inspect', { method: 'POST', body: fd });
      if (resp.ok) {
        s.sampleCache[sc.key] = await resp.json();
      }
    }
    if (s.sourceMode === 'sample' && s.sampleCache[s.sampleKey]) {
      s.result = s.sampleCache[s.sampleKey];
    }
    toast(`Scanned all ${STORE.samples.length} Pune–Alandi demo corridors on GPU`);
  } catch (err) {
    toast(String(err.message || err));
  } finally {
    s.batchBusy = false;
    if (onDone) app.refresh();
  }
}

function renderReticleOverlaySvg(res, activeRankIdx, liveEval) {
  if (!res || !liveEval || !liveEval.breakdown.length) return '';
  const rects = liveEval.breakdown.map((d, idx) => {
    const [x1, y1, x2, y2] = d.bbox || [0, 0, 0, 0];
    const w = Math.max(2, x2 - x1);
    const h = Math.max(2, y2 - y1);
    return `<rect class="reticle-box" data-reticle-rank="${idx}" data-active="${idx === activeRankIdx}" x="${x1}" y="${y1}" width="${w}" height="${h}" rx="4"></rect>`;
  }).join('');
  return `<svg class="reticle-overlay" viewBox="0 0 ${res.width} ${res.height}" preserveAspectRatio="xMidYMid meet" aria-hidden="true">${rects}</svg>`;
}

async function studioView(ctx) {
  await ensureBootstrap();
  updateNavCurrent(ctx.route.path);

  const s = STORE.studio;
  const studioHeadHtml = `
    <div class="view-head" data-region="head">
      <div>
        <h1>Optical Studio</h1>
        <p class="muted">Full-resolution OpenCV privacy masking, FP16 2x2 tiled YOLOv8 ensemble, and live HPI sensitivity proof.</p>
      </div>
      <div class="view-actions">
        <button type="button" class="btn subtle" id="batchScanBtn" ${s.batchBusy ? 'disabled' : ''}>
          ${s.batchBusy ? 'Scanning 3 Corridors…' : 'Batch Scan All 3 Corridors'}
        </button>
        <div class="segments" role="group" aria-label="Optical display mode">
          <button type="button" class="seg-btn" data-stage-mode="curtain" aria-pressed="${s.viewMode === 'curtain'}">Split-Curtain</button>
          <button type="button" class="seg-btn" data-stage-mode="loupe" aria-pressed="${s.viewMode === 'loupe'}">X-Ray Loupe</button>
          <button type="button" class="seg-btn" data-stage-mode="triptych" aria-pressed="${s.viewMode === 'triptych'}">3-Stage Sheet</button>
        </div>
      </div>
    </div>`;

  if (ctx.state === 'loading') {
    return `
      <section data-states="default,loading,error,denied">
        ${studioHeadHtml}
        <div class="studio-grid" data-region="studio" data-region-grow aria-busy="true">
          <div class="surface" style="height:560px"></div>
          <div class="surface" style="height:560px"></div>
        </div>
      </section>`;
  }

  const fallback = renderStateFallback(ctx.state, studioHeadHtml);
  if (fallback) {
    ctx.onMount((root) => {
      root.querySelector('#retryStateBtn')?.addEventListener('click', () => app.setState('default'));
    });
    return `<section data-states="default,loading,error,denied">${fallback}</section>`;
  }

  if (!s.result && !s.busy) {
    await runStudioInspection();
  }

  const res = s.result;
  const liveEval = res ? recomputeSceneClient(res.detections, s.dt, s.alpha, s.beta) : null;
  const focusedDet = liveEval?.breakdown?.[s.activeDefectIdx] || liveEval?.breakdown?.[0] || null;
  const cachedKeys = Object.keys(s.sampleCache);

  const html = `
  <section data-states="default,loading,error,denied">
    ${studioHeadHtml}

    <div class="studio-grid" data-region="studio" data-region-grow>
      <aside class="surface control-rail" aria-label="Inspection parameters">
        <div class="control-group">
          <div class="field-label">
            <span>1. Frame Source</span>
            <div class="segments">
              <button type="button" class="seg-btn" data-src-mode="sample" aria-pressed="${s.sourceMode === 'sample'}">Samples</button>
              <button type="button" class="seg-btn" data-src-mode="upload" aria-pressed="${s.sourceMode === 'upload'}">Upload</button>
            </div>
          </div>

          ${s.sourceMode === 'sample' ? `
            <div class="sample-list">
              ${STORE.samples.map((sc) => `
                <button type="button" class="sample-btn" data-sample-key="${esc(sc.key)}" aria-pressed="${s.sampleKey === sc.key}">
                  <strong>${esc(sc.label)}</strong>
                  <span>${esc(sc.tag)}</span>
                </button>
              `).join('')}
            </div>
          ` : `
            <label class="field-label" for="frameUploadInput">Upload road photograph</label>
            <input type="file" id="frameUploadInput" name="road_frame" accept="image/jpeg,image/png,image/webp">
            <span class="muted">${s.uploadedFile ? `Loaded: ${esc(s.uploadedFile.name)}` : 'Select a dashcam or smartphone road frame.'}</span>
          `}
        </div>

        <div class="control-group">
          <div class="field-label">
            <label for="corridorSelect">2. Corridor &amp; Geo-Tag</label>
            <span class="mono" style="font-size:11px;color:${s.gpsLocked ? 'var(--low)' : 'var(--info)'}">
              ${s.gpsLocked ? '● EXIF GPS' : '◎ Preset'}
            </span>
          </div>
          <select id="corridorSelect" name="corridor">
            ${STORE.corridors.map((c) => `
              <option value="${esc(c.name)}" ${c.name === s.corridor ? 'selected' : ''}>${esc(c.name)}</option>
            `).join('')}
          </select>
          <div class="coord-pair">
            <label for="latInput">
              <span class="muted">Latitude</span>
              <input type="number" id="latInput" name="latitude" inputmode="decimal" step="0.000001" value="${Number(s.lat).toFixed(6)}" class="mono">
            </label>
            <label for="lonInput">
              <span class="muted">Longitude</span>
              <input type="number" id="lonInput" name="longitude" inputmode="decimal" step="0.000001" value="${Number(s.lon).toFixed(6)}" class="mono">
            </label>
          </div>
          <div class="range-row">
            <label class="field-label" for="dtRange">
              <span>Traffic Exposure (D_t)</span>
              <span class="mono" id="dtValLabel">${s.dt.toFixed(2)}</span>
            </label>
            <input type="range" id="dtRange" name="dt" min="0.40" max="1.20" step="0.05" value="${s.dt}">
          </div>
        </div>

        <details class="calibration-details">
          <summary>
            <span>Detection &amp; HPI Calibration</span>
            <span class="muted mono">conf ${s.conf.toFixed(2)}</span>
          </summary>
          <div class="calibration-body">
            <label class="check-line">
              <input type="checkbox" id="tiledToggle" name="tiled_ensemble" ${s.tiledEnsemble ? 'checked' : ''}>
              <span>High-Accuracy 2x2 Tiled Ensemble</span>
            </label>
            <label class="check-line">
              <input type="checkbox" id="privacyToggle" name="privacy_shield" ${s.privacy ? 'checked' : ''}>
              <span>OpenCV Face &amp; Plate Shield</span>
            </label>
            <label class="check-line">
              <input type="checkbox" id="claheToggle" name="clahe_boost" ${s.clahe ? 'checked' : ''}>
              <span>CLAHE Contrast Boost (Night)</span>
            </label>
            <div class="range-row">
              <label class="field-label" for="confRange">
                <span>YOLOv8 Confidence</span>
                <span class="mono" id="confValLabel">${s.conf.toFixed(2)}</span>
              </label>
              <input type="range" id="confRange" name="conf" min="0.15" max="0.90" step="0.05" value="${s.conf}">
            </div>
            <div class="range-row">
              <label class="field-label" for="alphaRange">
                <span>Structural Weight (α)</span>
                <span class="mono" id="alphaValLabel">${s.alpha.toFixed(2)}</span>
              </label>
              <input type="range" id="alphaRange" name="alpha" min="0.10" max="0.95" step="0.05" value="${s.alpha}">
            </div>
            <div class="range-row">
              <label class="field-label" for="betaRange">
                <span>Traffic Weight (β)</span>
                <span class="mono" id="betaValLabel">${s.beta.toFixed(2)}</span>
              </label>
              <input type="range" id="betaRange" name="beta" min="0.05" max="0.90" step="0.05" value="${s.beta}">
            </div>
            <label class="range-row" for="weightsInput">
              <span class="muted">YOLOv8 Weights (.pt)</span>
              <input type="text" id="weightsInput" name="weights_path" autocomplete="off" spellcheck="false" value="${esc(s.weightsPath)}" class="mono">
            </label>
            <button type="button" class="btn subtle" id="rerunVisionBtn" ${s.busy ? 'disabled' : ''}>
              ${s.busy ? 'Running CUDA Pass…' : 'Re-run YOLOv8 Pass'}
            </button>
          </div>
        </details>

        <button type="button" class="btn primary" id="commitIncidentBtn" ${(!liveEval || liveEval.hazard_count === 0 || s.busy) ? 'disabled' : ''}>
          Log Top Defect to Municipal Ledger
        </button>
      </aside>

      <div class="stage-stack">
        <div class="surface">
          <div class="panel-toolbar">
            <span class="toolbar-status" title="${res ? `${esc(res.source_label)} · ${res.width}×${res.height}px · ${res.inference_ms} ms (${esc(res.pipeline_mode)})` : 'Loading frame…'}">
              <strong>${res ? esc(res.source_label) : 'Loading frame…'}</strong>
              <span class="muted mono">${res ? ` · ${res.width}×${res.height}px · ${res.inference_ms} ms (${esc(res.pipeline_mode)})` : ''}</span>
            </span>
            <span class="mono muted toolbar-status" title="${res ? `Privacy: ${res.privacy.faces_blurred}F / ${res.privacy.plates_blurred}P · Defects: ${liveEval.hazard_count}` : ''}">
              ${res ? `Privacy: ${res.privacy.faces_blurred}F / ${res.privacy.plates_blurred}P · Defects: ${liveEval.hazard_count}` : ''}
            </span>
          </div>

          ${!res ? `
            <div class="state-box" aria-busy="true">
              <p class="muted">Running full-resolution CUDA YOLOv8 ensemble pass…</p>
            </div>
          ` : s.viewMode === 'curtain' ? `
            <div class="curtain-viewport" id="curtainBox" style="--split:${s.splitPct}%">
              <img src="${esc(res.urls.privacy)}" alt="Privacy masked road input" fetchpriority="high">
              <div class="curtain-after-wrap">
                <img src="${esc(res.urls.annotated)}" alt="YOLOv8 road defect detection overlay">
              </div>
              ${renderReticleOverlaySvg(res, s.activeDefectIdx, liveEval)}
              <div class="curtain-divider" aria-hidden="true">
                <div class="curtain-knob">↔</div>
              </div>
              <span class="curtain-tag left">Privacy Masked (${res.privacy.faces_blurred}F · ${res.privacy.plates_blurred}P)</span>
              <span class="curtain-tag right">YOLOv8 Overlay (${liveEval.hazard_count} Defects)</span>
              <input type="range" class="curtain-scrubber" id="curtainRange" name="curtain_split" min="0" max="100" value="${s.splitPct}" aria-label="Optical comparison split position">
            </div>
          ` : s.viewMode === 'loupe' ? `
            <div class="loupe-viewport" id="loupeBox">
              <img src="${esc(res.urls.privacy)}" alt="Privacy masked road surface base" fetchpriority="high">
              <div class="loupe-reveal-layer">
                <img src="${esc(res.urls.annotated)}" alt="YOLOv8 X-Ray spotlight detection layer">
              </div>
              ${renderReticleOverlaySvg(res, s.activeDefectIdx, liveEval)}
              <div class="loupe-ring" aria-hidden="true"></div>
              <span class="curtain-tag left">Move pointer for YOLOv8 X-Ray Loupe</span>
              <span class="curtain-tag right">Defects: ${liveEval.hazard_count} · ${res.inference_ms} ms</span>
            </div>
          ` : `
            <div class="triptych-grid">
              <div class="triptych-card">
                <div class="triptych-head"><strong>1. Raw Input</strong><span class="muted mono">Sensor</span></div>
                <div class="triptych-frame"><img src="${esc(res.urls.raw)}" alt="Raw input road image"></div>
              </div>
              <div class="triptych-card">
                <div class="triptych-head"><strong>2. Privacy Shield</strong><span class="muted mono">${res.privacy.faces_blurred}F · ${res.privacy.plates_blurred}P</span></div>
                <div class="triptych-frame"><img src="${esc(res.urls.privacy)}" alt="OpenCV privacy anonymized frame"></div>
              </div>
              <div class="triptych-card">
                <div class="triptych-head"><strong>3. YOLOv8 Ensemble</strong><span class="muted mono">${liveEval.hazard_count} Found</span></div>
                <div class="triptych-frame"><img src="${esc(res.urls.annotated)}" alt="YOLOv8 defect and HPI annotated output"></div>
              </div>
            </div>
          `}

          ${cachedKeys.length >= 2 ? `
            <div class="batch-strip" aria-label="Scanned corridor cache">
              ${STORE.samples.filter((sc) => s.sampleCache[sc.key]).map((sc) => {
                const cRes = s.sampleCache[sc.key];
                const cp = STORE.corridors.find((c) => c.name === sc.corridor);
                const cEval = recomputeSceneClient(cRes.detections, cp?.dt || s.dt, s.alpha, s.beta);
                return `
                  <button type="button" class="batch-card" data-cached-sample="${esc(sc.key)}">
                    <div>
                      <strong>${esc(sc.label.split('·')[0].trim())} · ${esc(cEval.dominant_hazard)}</strong>
                      <div class="muted mono">${cEval.hazard_count} defects · ${cRes.privacy.faces_blurred}F/${cRes.privacy.plates_blurred}P · ${cRes.inference_ms} ms</div>
                    </div>
                    ${sevBadge(cEval.severity)}
                  </button>`;
              }).join('')}
            </div>
          ` : ''}
        </div>

        <div class="surface" id="liveHpiPanel">
          ${renderHpiBreakdownMarkup(liveEval, focusedDet, s)}
        </div>
      </div>
    </div>
  </section>`;

  ctx.onMount((root) => {
    let loupeObserver = null;
    const loupeBox = root.querySelector('#loupeBox');
    if (loupeBox) {
      let rect = loupeBox.getBoundingClientRect();
      loupeObserver = new ResizeObserver(() => {
        rect = loupeBox.getBoundingClientRect();
      });
      loupeObserver.observe(loupeBox);
      loupeBox.addEventListener('pointermove', (e) => {
        if (!rect.width || !rect.height) return;
        const x = Math.max(0, Math.min(100, ((e.clientX - rect.left) / rect.width) * 100));
        const y = Math.max(0, Math.min(100, ((e.clientY - rect.top) / rect.height) * 100));
        loupeBox.style.setProperty('--mouse-x', `${x.toFixed(2)}%`);
        loupeBox.style.setProperty('--mouse-y', `${y.toFixed(2)}%`);
      });
    }

    root.querySelector('#batchScanBtn')?.addEventListener('click', async () => {
      await runBatchScanAllSamples(() => ctx.refresh());
    });

    root.querySelectorAll('[data-cached-sample]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const key = btn.dataset.cachedSample;
        if (!s.sampleCache[key]) return;
        s.sourceMode = 'sample';
        s.sampleKey = key;
        s.result = s.sampleCache[key];
        s.activeDefectIdx = 0;
        const sc = STORE.samples.find((x) => x.key === key);
        const cp = sc && STORE.corridors.find((c) => c.name === sc.corridor);
        if (cp) {
          s.corridor = cp.name;
          s.lat = cp.lat;
          s.lon = cp.lon;
          s.zone = cp.zone;
          s.dt = cp.dt;
          s.gpsLocked = false;
        }
        ctx.refresh();
      });
    });

    root.querySelectorAll('[data-stage-mode]').forEach((b) => {
      b.addEventListener('click', () => {
        s.viewMode = b.dataset.stageMode;
        ctx.refresh();
      });
    });

    root.querySelectorAll('[data-src-mode]').forEach((b) => {
      b.addEventListener('click', () => {
        s.sourceMode = b.dataset.srcMode;
        ctx.refresh();
      });
    });

    root.querySelectorAll('[data-sample-key]').forEach((b) => {
      b.addEventListener('click', async () => {
        s.sampleKey = b.dataset.sampleKey;
        const sc = STORE.samples.find((x) => x.key === s.sampleKey);
        if (sc) {
          const cp = STORE.corridors.find((c) => c.name === sc.corridor);
          if (cp) {
            s.corridor = cp.name;
            s.lat = cp.lat;
            s.lon = cp.lon;
            s.zone = cp.zone;
            s.dt = cp.dt;
            s.gpsLocked = false;
          }
        }
        if (s.sampleCache[s.sampleKey]) {
          s.result = s.sampleCache[s.sampleKey];
          s.activeDefectIdx = 0;
          ctx.refresh();
        } else {
          await runStudioInspection(() => ctx.refresh());
        }
      });
    });

    root.querySelector('#frameUploadInput')?.addEventListener('change', async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      s.uploadedFile = file;
      s.gpsLocked = false;
      await runStudioInspection(() => ctx.refresh());
    });

    root.querySelector('#corridorSelect')?.addEventListener('change', (e) => {
      const cp = STORE.corridors.find((c) => c.name === e.target.value);
      if (!cp) return;
      s.corridor = cp.name;
      s.zone = cp.zone;
      s.dt = cp.dt;
      if (!s.gpsLocked) {
        s.lat = cp.lat;
        s.lon = cp.lon;
      }
      ctx.refresh();
    });

    root.querySelector('#latInput')?.addEventListener('change', (e) => { s.lat = Number(e.target.value); });
    root.querySelector('#lonInput')?.addEventListener('change', (e) => { s.lon = Number(e.target.value); });

    function bindPanelInteractions(scope, currentEval) {
      wireSortableTable(scope.querySelector('#studioHpiTable'));
      scope.querySelector('#copyIncidentBriefBtn')?.addEventListener('click', (e) => {
        navigator.clipboard?.writeText(e.currentTarget.dataset.brief || '');
        toast('Copied incident brief to clipboard');
      });
      scope.querySelectorAll('tr[data-defect-rank]').forEach((row) => {
        const highlight = () => {
          const rankIdx = Number(row.dataset.defectRank);
          s.activeDefectIdx = rankIdx;
          root.querySelectorAll('.reticle-box').forEach((rBox) => {
            rBox.setAttribute('data-active', String(Number(rBox.dataset.reticleRank) === rankIdx));
          });
          const det = currentEval?.breakdown?.[rankIdx];
          const eqNode = scope.querySelector('#focusedEquationCallout');
          if (det && eqNode) {
            eqNode.innerHTML = renderEquationInnerMarkup(det);
          }
        };
        row.addEventListener('pointerenter', highlight);
        row.addEventListener('focusin', highlight);
      });
    }

    const refreshLiveFormulaOnly = () => {
      if (!s.result) return;
      s.sampleCache = {};
      const updated = recomputeSceneClient(s.result.detections, s.dt, s.alpha, s.beta);
      const panel = root.querySelector('#liveHpiPanel');
      if (panel) {
        const chosen = updated.breakdown[s.activeDefectIdx] || updated.breakdown[0] || null;
        panel.innerHTML = renderHpiBreakdownMarkup(updated, chosen, s);
        bindPanelInteractions(panel, updated);
      }
    };

    const bindRange = (sel, labelSel, prop) => {
      const elR = root.querySelector(sel);
      const lbl = root.querySelector(labelSel);
      elR?.addEventListener('input', () => {
        s[prop] = Number(elR.value);
        if (lbl) lbl.textContent = s[prop].toFixed(2);
        if (prop === 'dt' || prop === 'alpha' || prop === 'beta') refreshLiveFormulaOnly();
      });
    };
    bindRange('#dtRange', '#dtValLabel', 'dt');
    bindRange('#confRange', '#confValLabel', 'conf');
    bindRange('#alphaRange', '#alphaValLabel', 'alpha');
    bindRange('#betaRange', '#betaValLabel', 'beta');

    root.querySelector('#tiledToggle')?.addEventListener('change', async (e) => {
      s.tiledEnsemble = e.target.checked;
      s.sampleCache = {};
      await runStudioInspection(() => ctx.refresh());
    });
    root.querySelector('#privacyToggle')?.addEventListener('change', async (e) => {
      s.privacy = e.target.checked;
      s.sampleCache = {};
      await runStudioInspection(() => ctx.refresh());
    });
    root.querySelector('#claheToggle')?.addEventListener('change', async (e) => {
      s.clahe = e.target.checked;
      s.sampleCache = {};
      await runStudioInspection(() => ctx.refresh());
    });
    root.querySelector('#weightsInput')?.addEventListener('change', (e) => {
      s.weightsPath = e.target.value;
      s.sampleCache = {};
    });
    root.querySelector('#rerunVisionBtn')?.addEventListener('click', async () => {
      s.sampleCache = {};
      await runStudioInspection(() => ctx.refresh());
    });

    const curtainRange = root.querySelector('#curtainRange');
    const curtainBox = root.querySelector('#curtainBox');
    curtainRange?.addEventListener('input', () => {
      s.splitPct = Number(curtainRange.value);
      curtainBox?.style.setProperty('--split', `${s.splitPct}%`);
    });

    bindPanelInteractions(root, liveEval);

    root.querySelector('#commitIncidentBtn')?.addEventListener('click', async () => {
      if (!s.result) return;
      const currentScene = recomputeSceneClient(s.result.detections, s.dt, s.alpha, s.beta);
      const resp = await fetch('/api/incidents', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          location_name: s.corridor,
          latitude: s.lat,
          longitude: s.lon,
          road_zone: s.zone,
          scene_summary: currentScene,
          privacy_redactions: s.result.privacy.total_redactions,
        }),
      });
      if (!resp.ok) {
        toast('Could not log incident');
        return;
      }
      const data = await resp.json();
      STORE.incidents = data.incidents;
      STORE.summary = data.summary;
      const rec = data.record;
      toast(`Logged ${rec.incident_id} (HPI ${Number(rec.hpi_score).toFixed(2)})`, {
        undo: async () => {
          const del = await fetch(`/api/incidents/${encodeURIComponent(rec.incident_id)}`, { method: 'DELETE' });
          if (del.ok) {
            const dData = await del.json();
            STORE.incidents = dData.incidents;
            STORE.summary = dData.summary;
            toast(`Removed ${rec.incident_id}`);
          }
        },
      });
    });

    return () => {
      loupeObserver?.disconnect();
    };
  });

  return html;
}

function renderEquationInnerMarkup(det) {
  return `
    <span class="muted">Live Substituted Priority Calculation (Defect #${det.rank} · ${esc(det.hazard_type)} · ${esc(det.repair_sla)})</span>
    <div class="equation-line">
      HPI = min(100, 100 × [ ${det.alpha_norm.toFixed(2)}·(0.44×${det.type_weight.toFixed(2)} + 0.38×${det.area_factor.toFixed(3)} + 0.19×${det.confidence.toFixed(3)}) + ${det.beta_norm.toFixed(2)}·(${det.zone_weight.toFixed(2)}) ] × ${det.density_multiplier.toFixed(2)}) = <strong>${det.hpi_score.toFixed(3)}</strong>
    </div>`;
}

function renderHpiBreakdownMarkup(liveEval, focusedDet, s) {
  if (!liveEval || !liveEval.breakdown.length || !focusedDet) {
    return `<div class="state-box"><p class="muted">No road surface defects exceeded the ${s.conf.toFixed(2)} confidence threshold.</p></div>`;
  }
  const topDet = liveEval.breakdown[0];
  const brief = `Corridor: ${s.corridor} | GPS: ${Number(s.lat).toFixed(6)}, ${Number(s.lon).toFixed(6)} | Defect: ${topDet.hazard_type} | HPI: ${topDet.hpi_score.toFixed(3)} [${topDet.severity}] | SLA: ${topDet.repair_sla}`;
  return `
    <div class="panel-toolbar">
      <h2 id="studioTableCaption">Detected Road Defects &amp; HPI Vector Decomposition</h2>
      <div class="view-actions">
        ${sevBadge(liveEval.severity)}
        <button type="button" class="btn subtle" id="copyIncidentBriefBtn" data-brief="${esc(brief)}">Copy Incident Brief</button>
      </div>
    </div>
    <div class="table-region" role="region" aria-labelledby="studioTableCaption" tabindex="0">
      <table class="data-table" id="studioHpiTable">
        <caption class="sr-only">Detected road defects sortable by confidence, area, and HPI score</caption>
        <thead>
          <tr>
            <th scope="col" class="num" data-type="number" style="width:48px" title="Rank">
              <button type="button" class="sort-btn" commandfor="studioHpiTable" command="--sort"><span class="sort-label">#</span><span class="sort-icon" aria-hidden="true"></span></button>
            </th>
            <th scope="col" data-type="text" title="Defect Class">
              <button type="button" class="sort-btn" commandfor="studioHpiTable" command="--sort"><span class="sort-label">Defect Class</span><span class="sort-icon" aria-hidden="true"></span></button>
            </th>
            <th scope="col" class="num" data-type="number" style="width:82px" title="Confidence">
              <button type="button" class="sort-btn" commandfor="studioHpiTable" command="--sort"><span class="sort-label">Conf</span><span class="sort-icon" aria-hidden="true"></span></button>
            </th>
            <th scope="col" class="num" data-type="number" style="width:98px" title="Relative Area Ratio">
              <button type="button" class="sort-btn" commandfor="studioHpiTable" command="--sort"><span class="sort-label">Area A_rel</span><span class="sort-icon" aria-hidden="true"></span></button>
            </th>
            <th scope="col" class="num" data-type="number" style="width:66px" title="Hazard Class Weight">W_c</th>
            <th scope="col" class="num" data-type="number" style="width:66px" title="Traffic Density Factor">D_t</th>
            <th scope="col" class="num" data-type="number" aria-sort="descending" style="width:124px" title="Hazard Priority Index Score">
              <button type="button" class="sort-btn" commandfor="studioHpiTable" command="--sort"><span class="sort-label">HPI Score</span><span class="sort-icon" aria-hidden="true"></span></button>
            </th>
            <th scope="col" style="width:108px" title="Priority Tier">Priority</th>
          </tr>
        </thead>
        <tbody>
          ${liveEval.breakdown.map((d, idx) => `
            <tr data-defect-rank="${idx}" tabindex="0">
              <td class="num mono muted" data-value="${d.rank}">${d.rank}</td>
              <td data-value="${esc(d.hazard_type)}" title="${esc(d.hazard_type)}"><strong>${esc(d.hazard_type)}</strong></td>
              <td class="num mono" data-value="${d.confidence}">${(d.confidence * 100).toFixed(1)}%</td>
              <td class="num mono" data-value="${d.area_ratio}">${d.area_ratio.toFixed(4)}</td>
              <td class="num mono" data-value="${d.type_weight}">${d.type_weight.toFixed(2)}</td>
              <td class="num mono" data-value="${d.zone_weight}">${d.zone_weight.toFixed(2)}</td>
              <td class="num mono" data-value="${d.hpi_score}">
                <span class="inline-bar">
                  <span class="mini-track"><span class="mini-fill" style="width:${Math.min(100, d.hpi_score)}%"></span></span>
                  <strong>${d.hpi_score.toFixed(3)}</strong>
                </span>
              </td>
              <td>${sevBadge(d.severity)}</td>
            </tr>
          `).join('')}
        </tbody>
      </table>
    </div>
    <div class="equation-callout" id="focusedEquationCallout">
      ${renderEquationInnerMarkup(focusedDet)}
    </div>
  `;
}

async function queueView(ctx) {
  await ensureBootstrap();
  updateNavCurrent(ctx.route.path);

  const allRows = ctx.state === 'huge' ? buildHugeDataset(ctx.seed) : STORE.incidents;
  const qText = ctx.state === 'filtered' ? 'nonexistent-corridor-999' : (ctx.query.q || '');
  const sevF = ctx.query.sev || '';
  const stF = ctx.query.status || '';
  const corF = ctx.query.corridor || '';
  const openId = ctx.params.id || '';

  const filtered = allRows.filter((r) => {
    if (sevF && String(r.severity) !== sevF) return false;
    if (stF && String(r.status) !== stF) return false;
    if (corF && String(r.location_name) !== corF) return false;
    if (qText.trim()) {
      const needle = qText.trim().toLowerCase();
      const hay = `${r.incident_id} ${r.location_name} ${r.hazard_type} ${r.road_zone}`.toLowerCase();
      if (!hay.includes(needle)) return false;
    }
    return true;
  });

  filtered.sort((a, b) => Number(b.hpi_score) - Number(a.hpi_score));

  const queueHeadHtml = `
    <div class="view-head" data-region="head">
      <div>
        <h1>Dispatch Ledger</h1>
        <p class="muted">Municipal SLA triage table, multi-row crew dispatch, and persistent side-by-side record inspection.</p>
      </div>
      <div class="view-actions">
        <span class="muted mono" data-region="list-count">${ctx.state === 'loading' ? 'Loading…' : `${filtered.length.toLocaleString()} of ${allRows.length.toLocaleString()} records`}</span>
        <a class="btn primary" href="/api/incidents/export.csv" download>Export Municipal CSV</a>
      </div>
    </div>`;

  if (ctx.state === 'loading') {
    return `
      <section data-states="default,loading,empty,filtered,done,error,denied,huge">
        ${queueHeadHtml}
        <div data-region="ledger" data-region-grow aria-busy="true">
          <div class="ledger-layout">
            <div class="surface" style="height:480px"></div>
          </div>
          <div class="breakdown-pair">
            <div class="surface" style="height:140px"></div>
            <div class="surface" style="height:140px"></div>
          </div>
        </div>
      </section>`;
  }

  const fallback = renderStateFallback(ctx.state, queueHeadHtml);
  if (fallback) {
    ctx.onMount((root) => {
      root.querySelector('#retryStateBtn')?.addEventListener('click', () => app.setState('default'));
    });
    return `<section data-states="default,loading,empty,filtered,done,error,denied,huge">${fallback}</section>`;
  }

  const activeFilters = [
    sevF && { key: 'sev', label: `Priority: ${sevF}` },
    stF && { key: 'status', label: `Status: ${stF}` },
    corF && { key: 'corridor', label: `Corridor: ${corF}` },
    qText && { key: 'q', label: `Query: "${qText}"` },
  ].filter(Boolean);

  const uniqueCorridors = [...new Set(allRows.map((r) => r.location_name))].sort();
  const displayRows = filtered.slice(0, 150);
  const inspectedRecord = openId ? allRows.find((r) => String(r.incident_id) === String(openId)) : null;

  const classMap = new Map();
  for (const r of filtered) classMap.set(r.hazard_type, (classMap.get(r.hazard_type) || 0) + 1);
  const classEntries = [...classMap.entries()].sort((a, b) => b[1] - a[1]);

  const statusCounts = STORE.statuses.map((st) => [st, filtered.filter((r) => r.status === st).length]);

  const html = `
  <section data-states="default,loading,empty,filtered,done,error,denied,huge">
    ${queueHeadHtml}

    <div data-region="ledger" data-region-grow>
    <div class="ledger-layout ${openId ? 'has-inspector' : ''}">
      <div class="surface">
        <div class="filter-bar">
          <div class="filter-controls">
            <label class="sr-only" for="ledgerSearch">Filter dispatch ledger</label>
            <input type="search" id="ledgerSearch" name="q" autocomplete="off" data-focus-key="ledger-q" value="${esc(qText)}" placeholder="Filter ID, corridor, defect… (/)">
            <label class="sr-only" for="ledgerCorridor">Filter by corridor</label>
            <select id="ledgerCorridor" name="corridor">
              <option value="">All Corridors</option>
              ${uniqueCorridors.map((c) => `<option value="${esc(c)}" ${c === corF ? 'selected' : ''}>${esc(c)}</option>`).join('')}
            </select>
            <div class="segments" role="group" aria-label="Priority tier filter">
              ${[['', 'All'], ['Critical', 'Critical'], ['Moderate', 'Moderate'], ['Low', 'Low']].map(([val, lbl]) => `
                <button type="button" class="seg-btn" data-f-sev="${val}" aria-pressed="${sevF === val}">${lbl}</button>
              `).join('')}
            </div>
            <label class="sr-only" for="ledgerStatus">Filter by dispatch status</label>
            <select id="ledgerStatus" name="status">
              <option value="">All Statuses</option>
              ${STORE.statuses.map((st) => `<option value="${st}" ${st === stF ? 'selected' : ''}>${st}</option>`).join('')}
            </select>
          </div>

          ${activeFilters.length ? `
            <div class="filter-chips">
              ${activeFilters.map((f) => `
                <button type="button" class="btn chip-btn" data-clear-key="${f.key}">${esc(f.label)} ×</button>
              `).join('')}
              <button type="button" class="btn ghost chip-btn" id="clearAllFiltersBtn">Clear all filters</button>
            </div>
          ` : ''}
        </div>

        ${!filtered.length ? `
          <div class="state-box">
            <h2>No incidents match active filters</h2>
            <p class="muted">${activeFilters.map((f) => f.label).join(' · ') || 'No matching records'}</p>
            <button type="button" class="btn subtle" id="emptyClearBtn">Clear filters</button>
          </div>
        ` : `
          <div class="desktop-table-wrap table-region" role="region" aria-labelledby="dispatchCaption" tabindex="0">
            <table class="data-table" id="dispatchTable">
              <caption id="dispatchCaption" class="sr-only">Municipal road hazard dispatch queue</caption>
              <thead>
                <tr>
                  <th scope="col" class="col-check"><input type="checkbox" id="selectAllRows" aria-label="Select all visible incidents"></th>
                  <th scope="col" class="col-id" data-type="text">
                    <button type="button" class="sort-btn" commandfor="dispatchTable" command="--sort"><span class="sort-label">Incident ID</span><span class="sort-icon" aria-hidden="true"></span></button>
                  </th>
                  <th scope="col" data-type="text">
                    <button type="button" class="sort-btn" commandfor="dispatchTable" command="--sort"><span class="sort-label">Corridor</span><span class="sort-icon" aria-hidden="true"></span></button>
                  </th>
                  <th scope="col" class="col-defect" data-type="text">
                    <button type="button" class="sort-btn" commandfor="dispatchTable" command="--sort"><span class="sort-label">Defect Class</span><span class="sort-icon" aria-hidden="true"></span></button>
                  </th>
                  <th scope="col" class="col-sev">Priority</th>
                  <th scope="col" class="col-hpi num" data-type="number" aria-sort="descending">
                    <button type="button" class="sort-btn" commandfor="dispatchTable" command="--sort"><span class="sort-label">HPI</span><span class="sort-icon" aria-hidden="true"></span></button>
                  </th>
                  <th scope="col" class="col-status" data-type="text">
                    <button type="button" class="sort-btn" commandfor="dispatchTable" command="--sort"><span class="sort-label">Status</span><span class="sort-icon" aria-hidden="true"></span></button>
                  </th>
                  <th scope="col" class="col-act">Action</th>
                </tr>
              </thead>
              <tbody>
                ${displayRows.map((r) => `
                  <tr data-row data-id="${esc(r.incident_id)}" ${String(r.incident_id) === String(openId) ? 'data-current="true"' : ''}>
                    <td class="col-check"><input type="checkbox" data-select aria-label="Select ${esc(r.incident_id)}"></td>
                    <td class="col-id mono" data-value="${esc(r.incident_id)}"><a class="record-link" href="#/queue/${encodeURIComponent(r.incident_id)}">${esc(r.incident_id)}</a></td>
                    <td data-value="${esc(r.location_name)}" title="${esc(r.location_name)}"><strong>${esc(r.location_name)}</strong></td>
                    <td class="col-defect" data-value="${esc(r.hazard_type)}">${esc(r.hazard_type)}</td>
                    <td class="col-sev">${sevBadge(r.severity)}</td>
                    <td class="col-hpi num mono" data-value="${Number(r.hpi_score)}"><strong>${Number(r.hpi_score).toFixed(3)}</strong></td>
                    <td class="col-status" data-value="${esc(r.status)}">${statusBadge(r.status)}</td>
                    <td class="col-act">
                      <select class="row-status-select" name="status_${esc(r.incident_id)}" data-row-status="${esc(r.incident_id)}" aria-label="Dispatch status for ${esc(r.incident_id)}">
                        ${STORE.statuses.map((st) => `<option value="${st}" ${r.status === st ? 'selected' : ''}>${st}</option>`).join('')}
                      </select>
                    </td>
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>

          <div class="mobile-cards">
            ${displayRows.slice(0, 30).map((r) => `
              <div class="mobile-card" data-mobile-id="${esc(r.incident_id)}">
                <div style="display:flex;justify-content:space-between;align-items:center">
                  <strong class="mono">${esc(r.incident_id)}</strong>
                  ${sevBadge(r.severity)}
                </div>
                <strong>${esc(r.location_name)}</strong>
                <span class="muted">${esc(r.hazard_type)} · HPI <span class="mono">${Number(r.hpi_score).toFixed(3)}</span> · ${esc(r.status)}</span>
                <div class="view-actions">
                  <a class="btn subtle" href="#/queue/${encodeURIComponent(r.incident_id)}">Inspect</a>
                  <button type="button" class="btn primary" data-mob-dispatch="${esc(r.incident_id)}" ${r.status === 'Dispatched' ? 'disabled' : ''}>Dispatch</button>
                </div>
              </div>
            `).join('')}
          </div>
        `}
      </div>

      <aside id="ledgerInspector" class="surface inspector-pane" ${openId ? '' : 'hidden'} aria-label="Incident record inspector">
        ${openId ? renderRecordInspectorMarkup(inspectedRecord, openId) : ''}
      </aside>
    </div>

    <div class="breakdown-pair">
      <div class="surface breakdown-card">
        <div class="instrument-head">
          <h2>Defects by Structural Class</h2>
          <span class="muted">Filter queue by class</span>
        </div>
        ${classEntries.length ? classEntries.map(([clsName, cnt]) => {
          const pct = Math.round((cnt / Math.max(filtered.length, 1)) * 100);
          return `
            <button type="button" class="dist-row" data-drill-q="${esc(clsName)}">
              <span>${esc(clsName)}</span>
              <span class="dist-track" aria-hidden="true"><span class="dist-fill" style="width:${pct}%"></span></span>
              <span class="num mono">${cnt}</span>
            </button>`;
        }).join('') : `<p class="muted">No matching defects.</p>`}
      </div>

      <div class="surface breakdown-card">
        <div class="instrument-head">
          <h2>Crew Dispatch Pipeline</h2>
          <span class="muted">Filter queue by state</span>
        </div>
        ${statusCounts.map(([stName, cnt]) => {
          const pct = Math.round((cnt / Math.max(filtered.length, 1)) * 100);
          return `
            <button type="button" class="dist-row" data-drill-status="${stName}">
              <span>${statusBadge(stName)}</span>
              <span class="dist-track" aria-hidden="true"><span class="dist-fill" style="width:${pct}%"></span></span>
              <span class="num mono">${cnt}</span>
            </button>`;
        }).join('')}
      </div>
    </div>
    </div>

    <div id="bulkBar" class="bulk-bar" hidden>
      <span class="mono" id="bulkCountLabel">0 selected</span>
      <button type="button" class="btn primary" data-bulk-status="Dispatched">Dispatch Selected</button>
      <button type="button" class="btn subtle" data-bulk-status="Resolved">Mark Resolved</button>
      <button type="button" class="btn ghost" id="bulkClearBtn">Clear</button>
    </div>
  </section>`;

  ctx.onMount((root) => {
    wireSortableTable(root.querySelector('#dispatchTable'));

    const searchEl = root.querySelector('#ledgerSearch');
    let searchTimer = 0;
    searchEl?.addEventListener('input', () => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => {
        ctx.setQuery({ q: searchEl.value, state: '' }, { replace: true });
      }, 140);
    });

    root.querySelector('#ledgerCorridor')?.addEventListener('change', (e) => ctx.setQuery({ corridor: e.target.value }));
    root.querySelector('#ledgerStatus')?.addEventListener('change', (e) => ctx.setQuery({ status: e.target.value }));
    root.querySelectorAll('[data-f-sev]').forEach((b) => {
      b.addEventListener('click', () => ctx.setQuery({ sev: b.dataset.fSev }));
    });
    root.querySelectorAll('[data-clear-key]').forEach((b) => {
      b.addEventListener('click', () => ctx.setQuery({ [b.dataset.clearKey]: '', state: '' }));
    });
    const clearAll = () => ctx.navigate('/queue', {});
    root.querySelector('#clearAllFiltersBtn')?.addEventListener('click', clearAll);
    root.querySelector('#emptyClearBtn')?.addEventListener('click', clearAll);

    root.querySelectorAll('[data-row-status]').forEach((sel) => {
      sel.addEventListener('change', () => {
        const iid = sel.dataset.rowStatus;
        applyStatusUpdates({ [iid]: sel.value }, `${iid} → ${sel.value}`, () => ctx.refresh());
      });
    });

    root.querySelectorAll('[data-mob-dispatch]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const iid = btn.dataset.mobDispatch;
        applyStatusUpdates({ [iid]: 'Dispatched' }, `${iid} → Dispatched`, () => ctx.refresh());
      });
    });

    root.querySelectorAll('[data-drill-q]').forEach((row) => {
      row.addEventListener('click', () => ctx.setQuery({ q: row.dataset.drillQ }));
    });
    root.querySelectorAll('[data-drill-status]').forEach((row) => {
      row.addEventListener('click', () => ctx.setQuery({ status: row.dataset.drillStatus }));
    });

    const bulkBar = root.querySelector('#bulkBar');
    const bulkCount = root.querySelector('#bulkCountLabel');
    const selectAllBox = root.querySelector('#selectAllRows');
    const tableBody = root.querySelector('#dispatchTable tbody');

    const nav = tableBody ? listNav(tableBody, {
      multi: true,
      clickOpens: true,
      onOpen: (id) => ctx.navigate(`/queue/${encodeURIComponent(id)}`, ctx.query),
      onSelect: (ids) => {
        if (bulkBar && bulkCount) {
          bulkBar.hidden = ids.length === 0;
          bulkCount.textContent = `${ids.length} selected`;
        }
        if (selectAllBox) selectAllBox.checked = ids.length > 0 && ids.length >= displayRows.length;
      },
    }) : null;

    selectAllBox?.addEventListener('change', () => nav?.selectAll(selectAllBox.checked));
    root.querySelector('#bulkClearBtn')?.addEventListener('click', () => nav?.clear());
    root.querySelectorAll('[data-bulk-status]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const ids = nav?.selected() || [];
        if (!ids.length) return;
        const targetSt = btn.dataset.bulkStatus;
        const patch = Object.fromEntries(ids.map((id) => [id, targetSt]));
        applyStatusUpdates(patch, `Updated ${ids.length} incidents to ${targetSt}`, () => ctx.refresh());
      });
    });

    const inspectorEl = root.querySelector('#ledgerInspector');
    let inspDrawer = null;
    if (inspectorEl && openId) {
      inspDrawer = drawer(inspectorEl, {
        modal: false,
        onClose: () => ctx.navigate('/queue', ctx.query),
      });
      inspDrawer.open();
      inspectorEl.querySelector('#closeInspectorBtn')?.addEventListener('click', () => inspDrawer.close());
      inspectorEl.querySelectorAll('[data-insp-status]').forEach((btn) => {
        btn.addEventListener('click', () => {
          applyStatusUpdates({ [openId]: btn.dataset.inspStatus }, `${openId} → ${btn.dataset.inspStatus}`, () => ctx.refresh());
        });
      });
      inspectorEl.querySelector('#copyJsonBtn')?.addEventListener('click', (e) => {
        navigator.clipboard?.writeText(e.currentTarget.dataset.json || '');
        toast(`Copied ${openId} JSON payload`);
      });
    }

    const unSlash = keys({
      '/': { run: () => { searchEl?.focus(); return true; }, label: 'Focus ledger search', group: 'Ledger' },
    });

    return () => {
      clearTimeout(searchTimer);
      unSlash();
      nav?.destroy();
      inspDrawer?.destroy();
    };
  });

  return html;
}

function renderRecordInspectorMarkup(rec, openId) {
  if (!rec) {
    return `
      <div class="peek-head">
        <h2>Record not found</h2>
        <button type="button" class="btn subtle" id="closeInspectorBtn" aria-label="Close record inspector">Close</button>
      </div>
      <p class="muted">No municipal incident exists with ID <code class="mono">${esc(openId)}</code>.</p>`;
  }
  const rawJson = JSON.stringify(rec, null, 2);
  return `
    <div class="peek-head">
      <div>
        <span class="mono muted">${esc(rec.incident_id)}</span>
        <h2>${esc(rec.location_name)}</h2>
      </div>
      <button type="button" class="btn subtle" id="closeInspectorBtn" aria-label="Close record inspector">Close</button>
    </div>
    <div style="display:flex;gap:6px;margin-bottom:10px">
      ${sevBadge(rec.severity)}
      ${statusBadge(rec.status)}
    </div>
    <div class="kv-grid">
      <div class="kv-item"><span>HPI Score</span><strong class="mono" title="${Number(rec.hpi_score).toFixed(3)} / 100">${Number(rec.hpi_score).toFixed(3)} / 100</strong></div>
      <div class="kv-item"><span>Defect Class</span><strong title="${esc(rec.hazard_type)} (×${rec.hazard_count})">${esc(rec.hazard_type)} (×${rec.hazard_count})</strong></div>
      <div class="kv-item"><span>Road Functional Zone</span><strong title="${esc(rec.road_zone)}">${esc(rec.road_zone)}</strong></div>
      <div class="kv-item"><span>Target SLA</span><strong title="${esc(rec.repair_sla)}">${esc(rec.repair_sla)}</strong></div>
      <div class="kv-item"><span>GPS Coordinates</span><strong class="mono" title="${Number(rec.latitude).toFixed(6)}, ${Number(rec.longitude).toFixed(6)}">${Number(rec.latitude).toFixed(6)}, ${Number(rec.longitude).toFixed(6)}</strong></div>
      <div class="kv-item"><span>YOLOv8 Confidence</span><strong class="mono" title="${(Number(rec.confidence) * 100).toFixed(1)}% · Area ${(Number(rec.area_ratio) * 100).toFixed(2)}%">${(Number(rec.confidence) * 100).toFixed(1)}% · Area ${(Number(rec.area_ratio) * 100).toFixed(2)}%</strong></div>
      <div class="kv-item"><span>Privacy Redactions</span><strong class="mono" title="${rec.privacy_redactions} masked">${rec.privacy_redactions} masked</strong></div>
      <div class="kv-item"><span>Logged Timestamp</span><strong class="mono" title="${esc(rec.timestamp)}">${esc(rec.timestamp)}</strong></div>
    </div>
    <div class="view-actions" style="margin-bottom:12px">
      <button type="button" class="btn primary" data-insp-status="Dispatched" ${rec.status === 'Dispatched' ? 'disabled' : ''}>Dispatch Crew</button>
      <button type="button" class="btn subtle" data-insp-status="Resolved" ${rec.status === 'Resolved' ? 'disabled' : ''}>Mark Resolved</button>
      <button type="button" class="btn subtle" id="copyJsonBtn" data-json="${esc(rawJson)}">Copy JSON</button>
    </div>
    <details class="calibration-details">
      <summary><span>Raw Telemetry Record (JSON)</span></summary>
      <pre class="mono" style="padding:10px;font-size:11px;overflow-x:auto">${esc(rawJson)}</pre>
    </details>
  `;
}

async function systemView(ctx) {
  await ensureBootstrap();
  updateNavCurrent(ctx.route.path);

  const rt = STORE.runtime;
  const md = STORE.metadata;

  return `
  <section data-states="default">
    <div class="view-head" data-region="head">
      <div>
        <h1>System &amp; Team</h1>
        <p class="muted">${esc(md.title || 'R.V AI — Geo-Spatial Computer Vision for Urban Infrastructure Monitoring')}</p>
      </div>
      <span class="engine-indicator mono">${esc(rt.device_label || 'CUDA FP16')}</span>
    </div>

    <div class="pipeline-strip" data-region="pipeline">
      <div class="pipeline-step">
        <span class="step-index">01 · INGESTION</span>
        <h2>Sensor &amp; EXIF Loader</h2>
        <code class="mono muted">server.py</code>
        <p class="muted">Full-resolution dashcam &amp; smartphone decoder with DMS EXIF GPS extraction.</p>
      </div>
      <div class="pipeline-step">
        <span class="step-index">02 · PRIVACY SHIELD</span>
        <h2>OpenCV Redaction</h2>
        <code class="mono muted">modules/privacy_filter.py</code>
        <p class="muted">Haar cascades + YCrCb skin/Laplacian verification + ANPR character-band masking.</p>
      </div>
      <div class="pipeline-step">
        <span class="step-index">03 · VISION ENSEMBLE</span>
        <h2>YOLOv8 FP16 Tiled</h2>
        <code class="mono muted">modules/detector.py</code>
        <p class="muted">1024px TTA pass + 2×2 overlapping road tiles across dual pretrained YOLOv8m/s weights.</p>
      </div>
      <div class="pipeline-step">
        <span class="step-index">04 · PRIORITY MATH</span>
        <h2>HPI Scoring Engine</h2>
        <code class="mono muted">modules/hpi_engine.py</code>
        <p class="muted">0–100 composite index balancing defect severity W_c, footprint A_rel, and traffic D_t.</p>
      </div>
      <div class="pipeline-step">
        <span class="step-index">05 · DISPATCH RIG</span>
        <h2>Spatial GIS &amp; Queue</h2>
        <code class="mono muted">web/ + geo_mapper.py</code>
        <p class="muted">Precision instrument workspace, chainage risk profile, and undoable SLA dispatch ledger.</p>
      </div>
    </div>

    <div class="sys-two-col" data-region="specs">
      <div class="surface" style="padding:16px">
        <h2 style="margin-bottom:10px">Hazard Priority Index (HPI) Mathematical Specification</h2>
        <div class="equation-callout" style="border:1px solid var(--hairline);border-radius:6px">
          <div class="equation-line">A_rel = (w_box × h_box) / (W_frame × H_frame)</div>
          <div class="equation-line">S_area = min(1.0, sqrt(A_rel / 0.12))</div>
          <div class="equation-line">HPI = min(100, 100 × [ α̂·(0.44·W_c + 0.38·S_area + 0.19·C) + β̂·D_t ] × M_density)</div>
          <div class="equation-line">M_density = min(1.25, 1 + 0.06 × (N − 1))</div>
        </div>
        <table class="team-ledger" style="margin-top:10px">
          <thead><tr><th scope="col">Parameter</th><th scope="col">Domain Specification</th></tr></thead>
          <tbody>
            <tr><td class="mono">W_c</td><td>Pothole 1.00 · Alligator 0.82 · Structural 0.72 · Transverse 0.62 · Longitudinal 0.55</td></tr>
            <tr><td class="mono">D_t</td><td>Highway 1.00 · Campus/Hospital 0.90 · Arterial 0.85 · Residential 0.60 · Rural 0.45</td></tr>
            <tr><td class="mono">SLA Tiers</td><td>Critical ≥ 70.0 (&lt;24h) · Moderate 40.0–69.9 (&lt;72h) · Low &lt; 40.0 (14d)</td></tr>
          </tbody>
        </table>
      </div>

      <div class="surface" style="padding:16px">
        <h2 style="margin-bottom:10px">Local Runtime &amp; Pretrained Weights Telemetry</h2>
        <table class="team-ledger">
          <tbody>
            <tr><td class="muted">Execution Mode</td><td><strong>100% Local Offline Execution (Zero Cloud APIs)</strong></td></tr>
            <tr><td class="muted">GPU Accelerator</td><td class="mono">${esc(rt.device_label || 'NVIDIA RTX CUDA')}</td></tr>
            <tr><td class="muted">Active Ensemble</td><td class="mono">${esc((rt.loaded_models || []).join(' + '))}</td></tr>
            <tr><td class="muted">PyTorch / CUDA</td><td class="mono">${esc(rt.pytorch_version || '')}</td></tr>
            <tr><td class="muted">OpenCV Build</td><td class="mono">${esc(rt.opencv_version || '')}</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="surface" style="padding:16px" data-region="team">
      <h2 style="margin-bottom:8px">Project Team &amp; Strict Module Ownership</h2>
      <table class="team-ledger">
        <thead>
          <tr>
            <th scope="col">Team Member</th>
            <th scope="col" class="num" style="width:100px">Roll No.</th>
            <th scope="col" class="num" style="width:150px">PRN</th>
            <th scope="col">Engineering Domain</th>
            <th scope="col">Owned Source Modules</th>
          </tr>
        </thead>
        <tbody>
          ${STORE.team.map((m) => `
            <tr>
              <td><strong>${esc(m.name)}</strong></td>
              <td class="num mono">${esc(m.roll_no)}</td>
              <td class="num mono">${esc(m.prn)}</td>
              <td>${esc(m.domain)}</td>
              <td class="mono">${esc(m.modules)}</td>
            </tr>
          `).join('')}
        </tbody>
      </table>
      <div class="academic-foot">
        <span><strong>${esc(md.institution || 'MIT Academy of Engineering (MITAOE), Department of Information Technology (SY B.Tech)')}</strong></span>
        <span>Project Guide: <strong>${esc(md.guide || 'Mr. Dushyant Potdar')}</strong></span>
      </div>
    </div>
  </section>`;
}

function toggleTheme() {
  const explicit = document.documentElement.getAttribute('data-theme');
  const isDark = explicit ? explicit === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  document.documentElement.setAttribute('data-theme', isDark ? 'light' : 'dark');
}

const app = createApp({
  root: '#view',
  routes: {
    '/': commandOverviewView,
    '/studio': studioView,
    '/queue': queueView,
    '/queue/:id': queueView,
    '/system': systemView,
  },
});

const cmdPalette = palette(
  [
    { label: 'Go to Corridor Command', key: 'g c', keywords: 'map overview home', run: () => app.navigate('/') },
    { label: 'Go to Optical Studio', key: 'g i', keywords: 'upload inspect yolo camera pothole', run: () => app.navigate('/studio') },
    { label: 'Switch Optical Studio to X-Ray Loupe', keywords: 'loupe spotlight xray lens', run: async () => {
      STORE.studio.viewMode = 'loupe';
      await app.navigate('/studio');
      app.refresh();
    } },
    { label: 'Batch Scan All 3 Demo Corridors on GPU', keywords: 'batch scan benchmark all samples', run: async () => {
      await app.navigate('/studio');
      await runBatchScanAllSamples(() => app.refresh());
    } },
    { label: 'Go to Dispatch Ledger', key: 'g q', keywords: 'queue table triage csv status', run: () => app.navigate('/queue') },
    { label: 'Go to System & Team', key: 'g s', keywords: 'architecture formula mitaoe team', run: () => app.navigate('/system') },
    { label: 'Filter Ledger: Critical (<24h SLA)', keywords: 'critical urgent red', run: () => app.navigate('/queue', { sev: 'Critical' }) },
    { label: 'Filter Ledger: Pending Dispatch', keywords: 'pending open', run: () => app.navigate('/queue', { status: 'Pending' }) },
    { label: 'Load Sample 03: MITAOE Campus Privacy Test', keywords: 'face plate dashcam sample', run: async () => {
      STORE.studio.sourceMode = 'sample';
      STORE.studio.sampleKey = '03_dashcam_privacy_pothole.jpg';
      STORE.studio.result = STORE.studio.sampleCache['03_dashcam_privacy_pothole.jpg'] || null;
      await app.navigate('/studio');
    } },
    { label: 'Toggle Light / Dark Theme', key: 't', keywords: 'dark light mode appearance', run: toggleTheme },
    { label: 'Export Municipal Dispatch CSV', keywords: 'download report csv', run: () => { location.href = '/api/incidents/export.csv'; } },
  ],
  {
    hotkey: 'mod+k',
    providers: [
      async (query) => {
        await ensureBootstrap();
        const q = query.trim().toLowerCase();
        return STORE.incidents
          .filter((r) => !q || `${r.incident_id} ${r.location_name} ${r.hazard_type}`.toLowerCase().includes(q))
          .slice(0, 15)
          .map((r) => ({
            label: `${r.incident_id} · ${r.location_name}`,
            detail: `${r.hazard_type} · HPI ${Number(r.hpi_score).toFixed(3)} · ${r.status}`,
            run: () => app.navigate(`/queue/${encodeURIComponent(r.incident_id)}`),
            actions: [
              { label: 'Inspect Record', run: () => app.navigate(`/queue/${encodeURIComponent(r.incident_id)}`) },
              { label: 'Dispatch Crew', run: () => applyStatusUpdates({ [r.incident_id]: 'Dispatched' }, `${r.incident_id} → Dispatched`, () => app.refresh()) },
              { label: 'Mark Resolved', run: () => applyStatusUpdates({ [r.incident_id]: 'Resolved' }, `${r.incident_id} → Resolved`, () => app.refresh()) },
            ],
          }));
      },
    ],
  }
);

keys({
  'g c': { run: () => app.navigate('/'), label: 'Corridor Command', group: 'Navigation' },
  'g i': { run: () => app.navigate('/studio'), label: 'Optical Studio', group: 'Navigation' },
  'g q': { run: () => app.navigate('/queue'), label: 'Dispatch Ledger', group: 'Navigation' },
  'g s': { run: () => app.navigate('/system'), label: 'System & Team', group: 'Navigation' },
  t: { run: toggleTheme, label: 'Toggle Light / Dark theme', group: 'Appearance' },
});

kbdHints(document.querySelector('.topbar'));
document.querySelector('#openPaletteBtn')?.addEventListener('click', () => cmdPalette.open());
document.querySelector('#themeToggleBtn')?.addEventListener('click', toggleTheme);
document.querySelector('#shortcutsBtn')?.addEventListener('click', () => keys.sheet());
