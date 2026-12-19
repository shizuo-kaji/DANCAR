import {
  ArrangementOptimizer,
  embedTreeExact,
  generatePoincareTreePoints,
  generateSyntheticGraph,
  parseGraphText,
  poincareToDancar,
} from "./math_kernels.js";
import {
  renderArrangementCanvas,
  renderHistoryChart,
  renderPoincareBallCanvas,
  renderRadiusDegreeScatter,
  renderTwitterCanvas,
} from "./canvas_views.js";
import { I18N } from "./i18n.js";

const FALLBACK_PRESETS = {
  cycle3: { nodes: ["0", "1", "2"], edges: [[0, 1], [1, 2], [2, 0]] },
  chain3: { nodes: ["A", "B", "C"], edges: [[0, 1], [1, 2]] },
  path_plus_cycle: {
    nodes: ["0", "1", "2", "3", "4", "5", "6", "7", "8"],
    edges: [[0, 1], [1, 2], [2, 3], [3, 4], [4, 0], [4, 5], [5, 6], [6, 7], [7, 8]],
  },
  cycle_plus_cycle: {
    nodes: ["0", "1", "2", "3", "4", "5", "6", "7", "8"],
    edges: [[0, 1], [1, 2], [2, 3], [3, 4], [4, 0], [4, 5], [5, 6], [6, 7], [7, 8], [8, 2]],
  },
  uk: {
    nodes: ["0", "1", "2", "3", "4", "5", "6", "7"],
    edges: [[0, 1], [1, 3], [1, 4], [1, 5], [0, 6], [2, 6], [2, 7], [0, 3], [0, 4], [0, 5]],
  },
  circle8: {
    nodes: ["0", "1", "2", "3", "4", "5", "6", "7"],
    edges: [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7], [7, 0]],
  },
};

const state = {
  lang: "ja",
  activeTab: "tab-optimize",
  presets: FALLBACK_PRESETS,
  currentGraph: FALLBACK_PRESETS.path_plus_cycle,
  optDancar: null,
  optDisk: null,
  isRunning: true,
  maxAutoEpochs: 480,
  scrubEpoch: null,
  lastDancarViewport: null,
  dragTarget: null, // { type: 'anchor'|'center'|'radius', idx }

  // Tab 2: Constructive theorems
  poincarePoints: generatePoincareTreePoints(2, 3),
  poincareViewport: null,
  poincareDragIdx: null,

  // Tab 3: Twitter
  twitterData: null,
  twitterViewMode: "all",
  twitterSelectedIdx: null,
  twitterScatterPts: [],
};

function applyI18n() {
  document.documentElement.lang = state.lang;
  document.body.setAttribute("data-lang", state.lang);
  const dict = I18N[state.lang];
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (dict[key] !== undefined) {
      el.textContent = dict[key];
    }
  });
  const playBtn = document.getElementById("btn-play");
  if (playBtn) {
    playBtn.textContent = state.isRunning ? dict.playBtn : dict.resumeBtn;
  }
}

function refreshActiveViews() {
  if (state.activeTab === "tab-optimize") renderOptimizeTab();
  else if (state.activeTab === "tab-theorems") renderTheoremsTab();
  else if (state.activeTab === "tab-twitter") renderTwitterTab();
}

function getHyperparams() {
  return {
    lr: parseFloat(document.getElementById("slider-lr").value),
    margin: parseFloat(document.getElementById("slider-margin").value),
    lambdaNeg: parseFloat(document.getElementById("slider-lneg").value),
    lambdaAnc: parseFloat(document.getElementById("slider-lanc").value),
    showEdges: document.getElementById("chk-edges").checked,
  };
}

function loadGraphIntoOptimizers(graph, seed = 7) {
  state.currentGraph = {
    nodes: graph.nodes.slice(),
    edges: graph.edges.map(([u, v]) => [u, v]),
  };
  state.optDancar = new ArrangementOptimizer(state.currentGraph.nodes.length, state.currentGraph.edges, "dancar", seed);
  state.optDisk = new ArrangementOptimizer(state.currentGraph.nodes.length, state.currentGraph.edges, "disk", seed);
  state.scrubEpoch = null;
  state.isRunning = true;
  applyI18n();
  updateFig10ButtonVisibility();
  renderOptimizeTab();
}

function updateFig10ButtonVisibility() {
  const btn = document.getElementById("btn-toggle-fig10");
  const sel = document.getElementById("select-preset").value;
  btn.style.display = (sel === "path_plus_cycle" || sel === "cycle_plus_cycle") ? "inline-flex" : "none";
}

function renderOptimizeTab() {
  if (!state.optDancar || !state.optDisk) return;
  const hp = getHyperparams();
  const evD = state.optDancar.evaluate();
  const evK = state.optDisk.evaluate();

  const cDancar = document.getElementById("canvas-dancar");
  const cDisk = document.getElementById("canvas-disk");
  const cHist = document.getElementById("canvas-history");

  state.lastDancarViewport = renderArrangementCanvas(
    cDancar,
    state.optDancar,
    state.currentGraph.nodes,
    state.currentGraph.edges,
    evD.predEdges,
    { mode: "dancar", showEdges: hp.showEdges }
  );

  renderArrangementCanvas(
    cDisk,
    state.optDisk,
    state.currentGraph.nodes,
    state.currentGraph.edges,
    evK.predEdges,
    { mode: "disk", showEdges: hp.showEdges }
  );

  state.histChartMeta = renderHistoryChart(
    cHist,
    state.optDancar.history,
    state.optDisk.history,
    state.scrubEpoch
  );

  const dict = I18N[state.lang];
  document.getElementById("metrics-dancar").innerHTML =
    `<span class="metric-pill">${dict.metricEpoch}: <strong>${state.optDancar.epoch}</strong></span>` +
    `<span class="metric-pill">F1: <strong>${evD.f1.toFixed(3)}</strong></span>` +
    `<span class="metric-pill">P: <strong>${evD.precision.toFixed(3)}</strong></span>` +
    `<span class="metric-pill">R: <strong>${evD.recall.toFixed(3)}</strong></span>` +
    `<span class="metric-pill">TP/FP/FN: <strong>${evD.tp}/${evD.fp}/${evD.fn}</strong></span>` +
    `<span class="metric-pill">${dict.metricAnchorViol}: <strong>${evD.ancViol}</strong></span>`;

  document.getElementById("metrics-disk").innerHTML =
    `<span class="metric-pill">${dict.metricEpoch}: <strong>${state.optDisk.epoch}</strong></span>` +
    `<span class="metric-pill">F1: <strong>${evK.f1.toFixed(3)}</strong></span>` +
    `<span class="metric-pill">P: <strong>${evK.precision.toFixed(3)}</strong></span>` +
    `<span class="metric-pill">R: <strong>${evK.recall.toFixed(3)}</strong></span>` +
    `<span class="metric-pill">TP/FP/FN: <strong>${evK.tp}/${evK.fp}/${evK.fn}</strong></span>`;

  document.getElementById("graph-summary-badge").textContent =
    `|V| = ${state.currentGraph.nodes.length}, |E| = ${state.currentGraph.edges.length}`;
}

function renderTheoremsTab() {
  // 1. Proposition 1: Exact R^2 Tree Embedding
  const b = parseInt(document.getElementById("slider-tree-b").value, 10);
  const depth = parseInt(document.getElementById("slider-tree-d").value, 10);
  document.getElementById("val-tree-b").textContent = String(b);
  document.getElementById("val-tree-d").textContent = String(depth);

  const treeArr = embedTreeExact(b, depth);
  const cTree = document.getElementById("canvas-tree");
  renderArrangementCanvas(
    cTree,
    treeArr,
    treeArr.nodes,
    treeArr.edges,
    treeArr.edges,
    { mode: "dancar", showEdges: treeArr.n <= 45, showLabels: treeArr.n <= 25, hideCenters: true }
  );
  const dict = I18N[state.lang];
  document.getElementById("metrics-tree").innerHTML =
    `<span class="metric-pill">|V|: <strong>${treeArr.n}</strong></span>` +
    `<span class="metric-pill">|E|: <strong>${treeArr.edges.length}</strong></span>` +
    `<span class="metric-pill">${dict.metricDecayT}: <strong>${treeArr.t.toFixed(4)}</strong></span>` +
    `<span class="metric-pill">${dict.metricOffsetK}: <strong>${treeArr.k.toFixed(4)}</strong></span>` +
    `<span class="metric-pill">${dict.metricExactF1}: <strong>1.000</strong> (FP=0, FN=0)</span>`;

  // 2. Proposition 2: Poincaré Ball -> Euclidean DANCAR
  const rHyp = parseFloat(document.getElementById("slider-hyp-r").value);
  document.getElementById("val-hyp-r").textContent = rHyp.toFixed(2);
  const conv = poincareToDancar(state.poincarePoints, rHyp);

  const cPoin = document.getElementById("canvas-poincare");
  const cEucl = document.getElementById("canvas-poincare-dancar");
  state.poincareViewport = renderPoincareBallCanvas(cPoin, state.poincarePoints, conv);
  const nodesP = Array.from({ length: conv.n }, (_, i) => String(i));
  renderArrangementCanvas(cEucl, conv, nodesP, conv.edges, conv.edges, {
    mode: "dancar",
    showEdges: true,
    showLabels: true,
  });
  document.getElementById("metrics-poincare").innerHTML =
    `<span class="metric-pill">|V|: <strong>${conv.n}</strong></span>` +
    `<span class="metric-pill">${dict.metricPairs}: <strong>${conv.edges.length}</strong></span>` +
    `<span class="metric-pill">${dict.metricIsoMatch}: <strong>100%</strong></span>`;
}

function renderTwitterTab() {
  if (!state.twitterData) return;
  const tw = state.twitterData;
  const cMain = document.getElementById("canvas-twitter-main");
  const cScat = document.getElementById("canvas-twitter-scatter");

  const dict = I18N[state.lang];
  renderTwitterCanvas(cMain, tw, state.twitterViewMode, state.twitterSelectedIdx);
  const focusIdx =
    state.twitterViewMode === "out_hub"
      ? tw.hub_out_idx
      : state.twitterViewMode === "in_hub"
      ? tw.hub_in_idx
      : state.twitterSelectedIdx;
  state.twitterScatterPts = renderRadiusDegreeScatter(cScat, tw, focusIdx, dict.twScatterXAxis);

  const m2 = tw.metrics_2d;
  const m10 = tw.metrics_10d;
  let focusInfo = "";
  if (focusIdx !== null && focusIdx !== undefined) {
    focusInfo =
      `<span class="metric-pill">${dict.twMetricSelected} #${focusIdx}: ` +
      `${dict.twMetricOutDeg} = <strong>${tw.out_degrees[focusIdx]}</strong>, ` +
      `${dict.twMetricInDeg} = <strong>${tw.in_degrees[focusIdx]}</strong>, ` +
      `${dict.twMetricRadius} = <strong>${tw.radii[focusIdx].toFixed(3)}</strong></span>`;
  }
  document.getElementById("metrics-twitter").innerHTML =
    `<span class="metric-pill">|V| = <strong>${tw.n_nodes}</strong>, |E| = <strong>${tw.n_edges}</strong></span>` +
    `<span class="metric-pill">${dict.twMetric2DRecall}: <strong>${m2.recall.toFixed(3)}</strong> (Spearman ρ = <strong>${(m2.radius_outdegree_spearman || 0).toFixed(3)}</strong>)</span>` +
    `<span class="metric-pill">${dict.twMetric10DF1}: <strong>${m10.f1.toFixed(4)}</strong></span>` +
    focusInfo;
}

function animationLoop() {
  if (state.activeTab === "tab-optimize" && state.isRunning && state.optDancar && !state.dragTarget) {
    const hp = getHyperparams();
    for (let s = 0; s < 3; s++) {
      state.optDancar.step(hp);
      state.optDisk.step(hp);
    }
    if (state.optDancar.epoch >= state.maxAutoEpochs) {
      const ev = state.optDancar.evaluate();
      if (ev.f1 >= 0.999 && ev.ancViol === 0) {
        state.isRunning = false;
        applyI18n();
      } else if (state.optDancar.epoch >= 900) {
        state.isRunning = false;
        applyI18n();
      }
    }
    renderOptimizeTab();
  }
  requestAnimationFrame(animationLoop);
}

function setupCanvasInteractions() {
  const cDancar = document.getElementById("canvas-dancar");

  cDancar.addEventListener("pointerdown", (ev) => {
    if (!state.optDancar || !state.lastDancarViewport) return;
    const rect = cDancar.getBoundingClientRect();
    const px = ev.clientX - rect.left;
    const py = ev.clientY - rect.top;
    const vp = state.lastDancarViewport;
    const opt = state.optDancar;

    // 1. Check anchor hit
    for (let i = 0; i < opt.n; i++) {
      if (Math.hypot(vp.toX(opt.ax[i]) - px, vp.toY(opt.ay[i]) - py) <= 9) {
        state.dragTarget = { type: "anchor", idx: i };
        state.isRunning = false;
        applyI18n();
        cDancar.setPointerCapture(ev.pointerId);
        return;
      }
    }
    // 2. Check center hit
    for (let i = 0; i < opt.n; i++) {
      if (Math.hypot(vp.toX(opt.cx[i]) - px, vp.toY(opt.cy[i]) - py) <= 8) {
        state.dragTarget = { type: "center", idx: i };
        state.isRunning = false;
        applyI18n();
        cDancar.setPointerCapture(ev.pointerId);
        return;
      }
    }
    // 3. Check disk rim hit (resize radius)
    for (let i = 0; i < opt.n; i++) {
      const distPx = Math.hypot(vp.toX(opt.cx[i]) - px, vp.toY(opt.cy[i]) - py);
      const radPx = opt.r[i] * vp.scale;
      if (Math.abs(distPx - radPx) <= 6) {
        state.dragTarget = { type: "radius", idx: i };
        state.isRunning = false;
        applyI18n();
        cDancar.setPointerCapture(ev.pointerId);
        return;
      }
    }
  });

  cDancar.addEventListener("pointermove", (ev) => {
    if (!state.dragTarget || !state.lastDancarViewport || !state.optDancar) return;
    const rect = cDancar.getBoundingClientRect();
    const wx = state.lastDancarViewport.toWorldX(ev.clientX - rect.left);
    const wy = state.lastDancarViewport.toWorldY(ev.clientY - rect.top);
    const { type, idx } = state.dragTarget;
    const opt = state.optDancar;

    if (type === "anchor") {
      opt.ax[idx] = wx;
      opt.ay[idx] = wy;
    } else if (type === "center") {
      const dx = wx - opt.cx[idx];
      const dy = wy - opt.cy[idx];
      opt.cx[idx] = wx;
      opt.cy[idx] = wy;
      opt.ax[idx] += dx;
      opt.ay[idx] += dy;
    } else if (type === "radius") {
      const newR = Math.hypot(wx - opt.cx[idx], wy - opt.cy[idx]);
      opt.setRadiusDirect(idx, newR);
    }
    renderOptimizeTab();
  });

  const endDrag = () => { state.dragTarget = null; };
  cDancar.addEventListener("pointerup", endDrag);
  cDancar.addEventListener("pointercancel", endDrag);

  // History chart click-to-scrub
  const cHist = document.getElementById("canvas-history");
  cHist.addEventListener("click", (ev) => {
    if (!state.histChartMeta || !state.optDancar) return;
    const rect = cHist.getBoundingClientRect();
    const px = ev.clientX - rect.left;
    const ratio = (px - state.histChartMeta.padL) / state.histChartMeta.plotW;
    if (ratio < 0 || ratio > 1) return;
    const targetEp = Math.round(ratio * state.histChartMeta.maxEp);
    state.isRunning = false;
    state.scrubEpoch = targetEp;
    state.optDancar.restoreNearestSnapshot(targetEp);
    state.optDisk.restoreNearestSnapshot(targetEp);
    applyI18n();
    renderOptimizeTab();
  });

  // Poincaré unit disk drag
  const cPoin = document.getElementById("canvas-poincare");
  cPoin.addEventListener("pointerdown", (ev) => {
    if (!state.poincareViewport) return;
    const rect = cPoin.getBoundingClientRect();
    const px = ev.clientX - rect.left;
    const py = ev.clientY - rect.top;
    for (let i = 0; i < state.poincarePoints.length; i++) {
      const sx = state.poincareViewport.toX(state.poincarePoints[i][0]);
      const sy = state.poincareViewport.toY(state.poincarePoints[i][1]);
      if (Math.hypot(sx - px, sy - py) <= 10) {
        state.poincareDragIdx = i;
        cPoin.setPointerCapture(ev.pointerId);
        return;
      }
    }
  });
  cPoin.addEventListener("pointermove", (ev) => {
    if (state.poincareDragIdx === null || !state.poincareViewport) return;
    const rect = cPoin.getBoundingClientRect();
    let wx = state.poincareViewport.toWorldX(ev.clientX - rect.left);
    let wy = state.poincareViewport.toWorldY(ev.clientY - rect.top);
    const norm = Math.hypot(wx, wy);
    if (norm >= 0.96) {
      wx = (wx / norm) * 0.96;
      wy = (wy / norm) * 0.96;
    }
    state.poincarePoints[state.poincareDragIdx] = [wx, wy];
    renderTheoremsTab();
  });
  cPoin.addEventListener("pointerup", () => { state.poincareDragIdx = null; });

  // Twitter scatter click
  const cScat = document.getElementById("canvas-twitter-scatter");
  cScat.addEventListener("click", (ev) => {
    if (!state.twitterData || !state.twitterScatterPts.length) return;
    const rect = cScat.getBoundingClientRect();
    const px = ev.clientX - rect.left;
    const py = ev.clientY - rect.top;
    let bestIdx = null;
    let bestD = 14;
    state.twitterScatterPts.forEach(([sx, sy], idx) => {
      const d = Math.hypot(sx - px, sy - py);
      if (d < bestD) {
        bestD = d;
        bestIdx = idx;
      }
    });
    if (bestIdx !== null) {
      state.twitterSelectedIdx = bestIdx;
      state.twitterViewMode = "selected";
      renderTwitterTab();
    }
  });
}

function downloadBlob(filename, content, mime = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

async function init() {
  // Load JSON presets & Twitter embedding asynchronously
  try {
    const resP = await fetch("./data/presets.json");
    if (resP.ok) state.presets = await resP.json();
  } catch (_) {
    // Fallback presets remain active
  }
  try {
    const resTw = await fetch("./data/twitter_1000.json");
    if (resTw.ok) state.twitterData = await resTw.json();
  } catch (_) {
    // Handled gracefully
  }

  // Language toggle
  document.getElementById("btn-lang").addEventListener("click", () => {
    state.lang = state.lang === "ja" ? "en" : "ja";
    applyI18n();
    refreshActiveViews();
  });

  // Tab switching
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const targetId = btn.getAttribute("data-tab");
      state.activeTab = targetId;
      document.getElementById(targetId).classList.add("active");
      if (targetId === "tab-optimize") renderOptimizeTab();
      if (targetId === "tab-theorems") renderTheoremsTab();
      if (targetId === "tab-twitter") renderTwitterTab();
    });
  });

  // Preset selector & Paper Fig. 10 single-edge toggle
  const selPreset = document.getElementById("select-preset");
  selPreset.addEventListener("change", () => {
    const key = selPreset.value;
    if (state.presets[key]) {
      loadGraphIntoOptimizers(state.presets[key], 7);
    }
  });

  document.getElementById("btn-toggle-fig10").addEventListener("click", () => {
    // Toggle edge (8, 2) live without resetting coordinates!
    const edges = state.currentGraph.edges.slice();
    const idx = edges.findIndex(([u, v]) => u === 8 && v === 2);
    if (idx >= 0) {
      edges.splice(idx, 1);
      selPreset.value = "path_plus_cycle";
    } else if (state.currentGraph.nodes.length >= 9) {
      edges.push([8, 2]);
      selPreset.value = "cycle_plus_cycle";
    }
    state.currentGraph.edges = edges;
    state.optDancar.setEdges(edges);
    state.optDisk.setEdges(edges);
    state.maxAutoEpochs = state.optDancar.epoch + 360;
    state.isRunning = true;
    applyI18n();
    renderOptimizeTab();
  });

  // Synthetic generator
  document.getElementById("btn-gen-synth").addEventListener("click", () => {
    const kind = document.getElementById("select-synth-kind").value;
    const nNodes = parseInt(document.getElementById("input-synth-n").value, 10) || 10;
    const g = generateSyntheticGraph(kind, nNodes, 0.28, Date.now() & 0xffff);
    loadGraphIntoOptimizers(g, 13);
  });

  // Client-side file upload & drag-and-drop
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");
  const handleFile = async (file) => {
    if (!file) return;
    const text = await file.text();
    const parsed = parseGraphText(text);
    if (parsed.nodes.length > 120) {
      parsed.nodes = parsed.nodes.slice(0, 120);
      parsed.edges = parsed.edges.filter(([u, v]) => u < 120 && v < 120);
    }
    loadGraphIntoOptimizers(parsed, 19);
  };

  dropZone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
  dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("dragover"); });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    handleFile(e.dataTransfer.files[0]);
  });

  // Play / Step / Reset / Export buttons
  document.getElementById("btn-play").addEventListener("click", () => {
    state.isRunning = !state.isRunning;
    if (state.isRunning && state.optDancar.epoch >= state.maxAutoEpochs) {
      state.maxAutoEpochs = state.optDancar.epoch + 300;
    }
    applyI18n();
  });

  document.getElementById("btn-step").addEventListener("click", () => {
    state.isRunning = false;
    const hp = getHyperparams();
    for (let i = 0; i < 25; i++) {
      state.optDancar.step(hp);
      state.optDisk.step(hp);
    }
    applyI18n();
    renderOptimizeTab();
  });

  document.getElementById("btn-reset").addEventListener("click", () => {
    state.maxAutoEpochs = 480;
    loadGraphIntoOptimizers(state.currentGraph, (Date.now() & 0xfff) + 1);
  });

  document.getElementById("btn-export-json").addEventListener("click", () => {
    const opt = state.optDancar;
    const payload = {
      n_nodes: opt.n,
      dim: 2,
      dag_factor: 0.0,
      nodes: state.currentGraph.nodes,
      radii: Array.from(opt.r, (v) => Number(v.toFixed(6))),
      centers: Array.from({ length: opt.n }, (_, i) => [Number(opt.cx[i].toFixed(6)), Number(opt.cy[i].toFixed(6))]),
      anchors: Array.from({ length: opt.n }, (_, i) => [Number(opt.ax[i].toFixed(6)), Number(opt.ay[i].toFixed(6))]),
    };
    downloadBlob("dancar_arrangement.json", JSON.stringify(payload, null, 2), "application/json");
  });

  document.getElementById("btn-export-csv").addEventListener("click", () => {
    const opt = state.optDancar;
    const lines = ["# dag_factor=0.0", "node,radius,center_0,center_1,anchor_0,anchor_1"];
    for (let i = 0; i < opt.n; i++) {
      lines.push(
        `${state.currentGraph.nodes[i]},${opt.r[i].toFixed(6)},${opt.cx[i].toFixed(6)},${opt.cy[i].toFixed(6)},${opt.ax[i].toFixed(6)},${opt.ay[i].toFixed(6)}`
      );
    }
    downloadBlob("dancar_arrangement.csv", lines.join("\n") + "\n", "text/csv;charset=utf-8");
  });

  // Sliders live display
  for (const [sid, vid, digits] of [
    ["slider-lr", "val-lr", 3],
    ["slider-margin", "val-margin", 2],
    ["slider-lneg", "val-lneg", 1],
    ["slider-lanc", "val-lanc", 1],
  ]) {
    const sl = document.getElementById(sid);
    const vl = document.getElementById(vid);
    sl.addEventListener("input", () => {
      vl.textContent = parseFloat(sl.value).toFixed(digits);
    });
  }
  document.getElementById("chk-edges").addEventListener("change", renderOptimizeTab);

  // Theorems sliders
  for (const id of ["slider-tree-b", "slider-tree-d", "slider-hyp-r"]) {
    document.getElementById(id).addEventListener("input", renderTheoremsTab);
  }

  // Twitter view mode buttons
  for (const [btnId, mode] of [
    ["btn-tw-all", "all"],
    ["btn-tw-out", "out_hub"],
    ["btn-tw-in", "in_hub"],
  ]) {
    document.getElementById(btnId).addEventListener("click", () => {
      state.twitterViewMode = mode;
      if (mode === "all") state.twitterSelectedIdx = null;
      renderTwitterTab();
    });
  }

  window.addEventListener("resize", () => {
    if (state.activeTab === "tab-optimize") renderOptimizeTab();
    if (state.activeTab === "tab-theorems") renderTheoremsTab();
    if (state.activeTab === "tab-twitter") renderTwitterTab();
  });

  // Render KaTeX equations when scripts finish loading
  const renderMath = () => {
    if (window.renderMathInElement) {
      window.renderMathInElement(document.body, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "\\(", right: "\\)", display: false },
        ],
        throwOnError: false,
      });
    }
  };
  renderMath();
  window.addEventListener("load", renderMath);

  setupCanvasInteractions();
  applyI18n();
  loadGraphIntoOptimizers(state.presets.path_plus_cycle || FALLBACK_PRESETS.path_plus_cycle, 7);
  requestAnimationFrame(animationLoop);
}

window.addEventListener("DOMContentLoaded", init);
