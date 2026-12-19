// High-DPI HTML5 Canvas renderers for DANCAR arrangements, charts, Poincaré balls, and Twitter hubs.

const PALETTE = [
  "#2b5c8f",
  "#c95d3f",
  "#2e8b6e",
  "#7a4e9e",
  "#c48f2b",
  "#3a87ad",
  "#b84a62",
  "#5b7c3a",
  "#8c564b",
  "#4a6572",
];

function hexToRgba(hex, alpha) {
  const v = parseInt(hex.slice(1), 16);
  const r = (v >> 16) & 255;
  const g = (v >> 8) & 255;
  const b = v & 255;
  return `rgba(${r},${g},${b},${alpha})`;
}

export function prepareCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(Math.round(rect.width), 240);
  const h = Math.max(Math.round(rect.height), 180);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function niceStep(span) {
  const raw = Math.max(span, 1e-6) / 5;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  if (norm < 1.5) return 1 * mag;
  if (norm < 3.5) return 2 * mag;
  if (norm < 7.5) return 5 * mag;
  return 10 * mag;
}

function formatTick(val, step) {
  if (Math.abs(val) < step * 1e-4) return "0";
  const decimals = step >= 1 ? 0 : step >= 0.1 ? 1 : step >= 0.01 ? 2 : 3;
  return val.toFixed(decimals);
}

export function computeViewport(cx, cy, ax, ay, r, w, h, padPx = 28) {
  const n = cx.length;
  if (n === 0) {
    return {
      toX: (x) => w / 2 + x * 100,
      toY: (y) => h / 2 - y * 100,
      toWorldX: (px) => (px - w / 2) / 100,
      toWorldY: (py) => (h / 2 - py) / 100,
      scale: 100,
      xmin: -1, xmax: 1, ymin: -1, ymax: 1,
    };
  }
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  for (let i = 0; i < n; i++) {
    xmin = Math.min(xmin, cx[i] - r[i], ax[i]);
    xmax = Math.max(xmax, cx[i] + r[i], ax[i]);
    ymin = Math.min(ymin, cy[i] - r[i], ay[i]);
    ymax = Math.max(ymax, cy[i] + r[i], ay[i]);
  }
  const spanX = Math.max(xmax - xmin, 0.2);
  const spanY = Math.max(ymax - ymin, 0.2);
  const availW = Math.max(w - 2 * padPx, 60);
  const availH = Math.max(h - 2 * padPx, 60);
  const scale = Math.min(availW / spanX, availH / spanY) * 0.92;
  const midX = 0.5 * (xmin + xmax);
  const midY = 0.5 * (ymin + ymax);

  return {
    scale,
    midX,
    midY,
    xmin: midX - w / (2 * scale),
    xmax: midX + w / (2 * scale),
    ymin: midY - h / (2 * scale),
    ymax: midY + h / (2 * scale),
    toX: (x) => w / 2 + (x - midX) * scale,
    toY: (y) => h / 2 - (y - midY) * scale,
    toWorldX: (px) => midX + (px - w / 2) / scale,
    toWorldY: (py) => midY - (py - h / 2) / scale,
  };
}

function drawGrid(ctx, vp, w, h) {
  const span = Math.max(vp.xmax - vp.xmin, vp.ymax - vp.ymin);
  const step = niceStep(span);
  ctx.save();
  ctx.strokeStyle = "#f1f5f9";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#94a3b8";
  ctx.font = "10.5px -apple-system, BlinkMacSystemFont, sans-serif";

  const xStart = Math.ceil(vp.xmin / step) * step;
  for (let gx = xStart; gx <= vp.xmax; gx += step) {
    const px = vp.toX(gx);
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();
    if (px > 24 && px < w - 24) {
      ctx.fillText(formatTick(gx, step), px + 2, h - 6);
    }
  }

  const yStart = Math.ceil(vp.ymin / step) * step;
  for (let gy = yStart; gy <= vp.ymax; gy += step) {
    const py = vp.toY(gy);
    ctx.beginPath();
    ctx.moveTo(0, py);
    ctx.lineTo(w, py);
    ctx.stroke();
    if (py > 14 && py < h - 16) {
      ctx.fillText(formatTick(gy, step), 5, py - 3);
    }
  }
  ctx.restore();
}

function drawArrow(ctx, x1, y1, x2, y2, color, dash = [], lineWidth = 1.35) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len < 10) return;
  const ux = dx / len;
  const uy = dy / len;
  const sx = x1 + ux * 6;
  const sy = y1 + uy * 6;
  const ex = x2 - ux * 7;
  const ey = y2 - uy * 7;

  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.moveTo(sx, sy);
  ctx.lineTo(ex, ey);
  ctx.stroke();

  ctx.setLineDash([]);
  const headLen = 6.5;
  const angle = Math.atan2(ey - sy, ex - sx);
  ctx.beginPath();
  ctx.moveTo(ex, ey);
  ctx.lineTo(ex - headLen * Math.cos(angle - 0.42), ey - headLen * Math.sin(angle - 0.42));
  ctx.lineTo(ex - headLen * Math.cos(angle + 0.42), ey - headLen * Math.sin(angle + 0.42));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

export function renderArrangementCanvas(canvas, state, nodes, trueEdges, predEdges, opts = {}) {
  const { ctx, w, h } = prepareCanvas(canvas);
  const { cx, cy, ax, ay, r } = state;
  const n = cx.length;
  const vp = opts.viewport || computeViewport(cx, cy, ax, ay, r, w, h);
  drawGrid(ctx, vp, w, h);

  // Sort disks largest first
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => r[b] - r[a]);
  const fillAlpha = n <= 25 ? 0.17 : n <= 120 ? 0.09 : 0.04;

  for (const idx of order) {
    const col = PALETTE[idx % PALETTE.length];
    const px = vp.toX(cx[idx]);
    const py = vp.toY(cy[idx]);
    const pr = Math.max(r[idx] * vp.scale, 1.2);

    ctx.beginPath();
    ctx.arc(px, py, pr, 0, 2 * Math.PI);
    ctx.fillStyle = hexToRgba(col, fillAlpha);
    ctx.fill();
    ctx.lineWidth = opts.highlightIdx === idx ? 2.2 : (n <= 40 ? 1.25 : 0.7);
    ctx.strokeStyle = hexToRgba(col, n <= 40 ? 0.82 : 0.45);
    ctx.stroke();

    // Subtle center '+' marker for interactive DANCAR
    if (!opts.hideCenters && n <= 35 && opts.mode !== "disk") {
      ctx.strokeStyle = hexToRgba(col, 0.75);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(px - 3, py);
      ctx.lineTo(px + 3, py);
      ctx.moveTo(px, py - 3);
      ctx.lineTo(px, py + 3);
      ctx.stroke();

      const apx = vp.toX(ax[idx]);
      const apy = vp.toY(ay[idx]);
      if (Math.hypot(apx - px, apy - py) > 4) {
        ctx.save();
        ctx.setLineDash([2, 2]);
        ctx.strokeStyle = hexToRgba(col, 0.5);
        ctx.beginPath();
        ctx.moveTo(px, py);
        ctx.lineTo(apx, apy);
        ctx.stroke();
        ctx.restore();
      }
    }
  }

  // Optional edge overlays (TP / FP / FN)
  if (opts.showEdges && n <= 45) {
    const trueSet = new Set(trueEdges.map(([u, v]) => `${u}:${v}`));
    const predSet = new Set(predEdges.map(([u, v]) => `${u}:${v}`));

    for (const [u, v] of trueEdges) {
      const key = `${u}:${v}`;
      if (predSet.has(key)) {
        drawArrow(ctx, vp.toX(ax[u]), vp.toY(ay[u]), vp.toX(ax[v]), vp.toY(ay[v]), "rgba(30,41,59,0.55)", [], 1.3);
      } else {
        drawArrow(ctx, vp.toX(ax[u]), vp.toY(ay[u]), vp.toX(ax[v]), vp.toY(ay[v]), "rgba(180,83,9,0.85)", [2, 3], 1.4);
      }
    }
    for (const [u, v] of predEdges) {
      const key = `${u}:${v}`;
      if (!trueSet.has(key)) {
        drawArrow(ctx, vp.toX(ax[u]), vp.toY(ay[u]), vp.toX(ax[v]), vp.toY(ay[v]), "rgba(185,28,28,0.8)", [5, 3], 1.35);
      }
    }
  }

  // Anchor points and labels
  const showLabels = opts.showLabels !== undefined ? opts.showLabels : n <= 32;
  const ptRadius = n <= 35 ? 4.2 : n <= 150 ? 2.5 : 1.6;
  ctx.font = "600 11px -apple-system, BlinkMacSystemFont, sans-serif";

  for (let i = 0; i < n; i++) {
    const col = PALETTE[i % PALETTE.length];
    const apx = vp.toX(ax[i]);
    const apy = vp.toY(ay[i]);

    ctx.beginPath();
    ctx.arc(apx, apy, ptRadius, 0, 2 * Math.PI);
    ctx.fillStyle = col;
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();

    if (showLabels && nodes && nodes[i] !== undefined) {
      ctx.fillStyle = "#0f172a";
      ctx.fillText(String(nodes[i]), apx + 6, apy - 5);
    }
  }

  return vp;
}

export function renderHistoryChart(canvas, histDancar, histDisk, scrubEpoch = null) {
  const { ctx, w, h } = prepareCanvas(canvas);
  const padL = 44, padR = 18, padT = 16, padB = 26;
  const plotW = Math.max(w - padL - padR, 40);
  const plotH = Math.max(h - padT - padB, 40);

  // Frame and Y-axis ticks (0.0, 0.5, 1.0 - non-colliding)
  ctx.strokeStyle = "#e2e8f0";
  ctx.fillStyle = "#64748b";
  ctx.font = "10.5px -apple-system, BlinkMacSystemFont, sans-serif";
  for (const yVal of [0.0, 0.25, 0.5, 0.75, 1.0]) {
    const py = padT + plotH * (1 - yVal);
    ctx.beginPath();
    ctx.moveTo(padL, py);
    ctx.lineTo(padL + plotW, py);
    ctx.stroke();
    ctx.fillText(yVal.toFixed(2), 8, py + 3);
  }

  const maxEp = Math.max(
    histDancar.length ? histDancar[histDancar.length - 1].epoch : 1,
    histDisk.length ? histDisk[histDisk.length - 1].epoch : 1,
    20
  );

  const xTicks = [0, Math.round(maxEp * 0.5), maxEp];
  for (const ep of xTicks) {
    const px = padL + (ep / maxEp) * plotW;
    ctx.fillText(String(ep), px - 8, h - 7);
  }

  function drawCurve(hist, key, color, dash = []) {
    if (hist.length < 2) return;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.9;
    ctx.setLineDash(dash);
    ctx.beginPath();
    hist.forEach((pt, idx) => {
      const px = padL + (pt.epoch / maxEp) * plotW;
      const py = padT + plotH * (1 - Math.max(0, Math.min(1, pt[key])));
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.restore();
  }

  drawCurve(histDancar, "f1", "#1e3a5f", []);
  drawCurve(histDisk, "f1", "#c95d3f", [5, 3]);

  // Inline legend
  ctx.fillStyle = "#1e3a5f";
  ctx.fillText("— DANCAR F1", padL + 8, padT + 12);
  ctx.fillStyle = "#c95d3f";
  ctx.fillText("-- Disk F1", padL + 105, padT + 12);

  if (scrubEpoch !== null) {
    const sx = padL + Math.min(1, Math.max(0, scrubEpoch / maxEp)) * plotW;
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(sx, padT);
    ctx.lineTo(sx, padT + plotH);
    ctx.stroke();
  }

  return { padL, plotW, maxEp };
}

export function renderPoincareBallCanvas(canvas, points, dancarConv) {
  const { ctx, w, h } = prepareCanvas(canvas);
  const radPx = Math.min(w, h) * 0.43;
  const ox = w / 2;
  const oy = h / 2;
  const toX = (x) => ox + x * radPx;
  const toY = (y) => oy - y * radPx;

  // Boundary of unit disk ||x|| = 1
  ctx.beginPath();
  ctx.arc(ox, oy, radPx, 0, 2 * Math.PI);
  ctx.fillStyle = "#f8fafc";
  ctx.fill();
  ctx.lineWidth = 1.6;
  ctx.strokeStyle = "#334155";
  ctx.stroke();

  // Axes
  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(ox - radPx, oy);
  ctx.lineTo(ox + radPx, oy);
  ctx.moveTo(ox, oy - radPx);
  ctx.lineTo(ox, oy + radPx);
  ctx.stroke();

  // Geodesic hyperbolic balls look exactly like Euclidean circles D_E(c_v, R_v) inside B^2!
  for (let i = 0; i < dancarConv.n; i++) {
    const col = PALETTE[i % PALETTE.length];
    ctx.beginPath();
    ctx.arc(toX(dancarConv.cx[i]), toY(dancarConv.cy[i]), dancarConv.r[i] * radPx, 0, 2 * Math.PI);
    ctx.fillStyle = hexToRgba(col, 0.11);
    ctx.fill();
    ctx.strokeStyle = hexToRgba(col, 0.45);
    ctx.lineWidth = 1;
    ctx.stroke();
  }

  // Adjacency segments
  ctx.strokeStyle = "rgba(30,58,95,0.45)";
  ctx.lineWidth = 1.2;
  for (const [u, v] of dancarConv.edges) {
    if (u < v) {
      ctx.beginPath();
      ctx.moveTo(toX(points[u][0]), toY(points[u][1]));
      ctx.lineTo(toX(points[v][0]), toY(points[v][1]));
      ctx.stroke();
    }
  }

  ctx.font = "600 10.5px -apple-system, BlinkMacSystemFont, sans-serif";
  for (let i = 0; i < points.length; i++) {
    const col = PALETTE[i % PALETTE.length];
    const px = toX(points[i][0]);
    const py = toY(points[i][1]);
    ctx.beginPath();
    ctx.arc(px, py, 4.5, 0, 2 * Math.PI);
    ctx.fillStyle = col;
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = "#0f172a";
    ctx.fillText(String(i), px + 6, py - 4);
  }

  return {
    toWorldX: (px) => (px - ox) / radPx,
    toWorldY: (py) => (oy - py) / radPx,
    toX,
    toY,
  };
}

export function renderTwitterCanvas(canvas, tw, viewMode, selectedIdx) {
  const { ctx, w, h } = prepareCanvas(canvas);
  const n = tw.n_nodes;
  const cx = tw.centers.map((p) => p[0]);
  const cy = tw.centers.map((p) => p[1]);
  const ax = tw.anchors.map((p) => p[0]);
  const ay = tw.anchors.map((p) => p[1]);
  const r = tw.radii;

  let activeNodes = null;
  let focusIdx = selectedIdx;

  if (viewMode === "out_hub") focusIdx = tw.hub_out_idx;
  else if (viewMode === "in_hub") focusIdx = tw.hub_in_idx;

  if (viewMode === "out_hub" || (viewMode === "selected" && focusIdx !== null)) {
    const set = new Set([focusIdx]);
    for (const [u, v] of tw.edges) {
      if (u === focusIdx) set.add(v);
      if (viewMode === "selected" && v === focusIdx) set.add(u);
    }
    activeNodes = Array.from(set);
  } else if (viewMode === "in_hub") {
    const set = new Set([focusIdx]);
    for (const [u, v] of tw.edges) {
      if (v === focusIdx) set.add(u);
    }
    activeNodes = Array.from(set);
  }

  const subCx = activeNodes ? activeNodes.map((i) => cx[i]) : cx;
  const subCy = activeNodes ? activeNodes.map((i) => cy[i]) : cy;
  const subAx = activeNodes ? activeNodes.map((i) => ax[i]) : ax;
  const subAy = activeNodes ? activeNodes.map((i) => ay[i]) : ay;
  const subR = activeNodes ? activeNodes.map((i) => r[i]) : r;
  const vp = computeViewport(subCx, subCy, subAx, subAy, subR, w, h);
  drawGrid(ctx, vp, w, h);

  const drawList = (activeNodes ? activeNodes.slice() : Array.from({ length: n }, (_, i) => i))
    .sort((a, b) => r[b] - r[a]);

  for (const idx of drawList) {
    const isFocus = idx === focusIdx;
    const col = PALETTE[idx % PALETTE.length];
    const px = vp.toX(cx[idx]);
    const py = vp.toY(cy[idx]);
    const pr = Math.max(r[idx] * vp.scale, 1.0);

    ctx.beginPath();
    ctx.arc(px, py, pr, 0, 2 * Math.PI);
    if (viewMode === "in_hub" && !isFocus) {
      ctx.strokeStyle = "rgba(15,23,42,0.38)";
      ctx.lineWidth = 0.8;
      ctx.stroke();
    } else if (isFocus) {
      ctx.fillStyle = viewMode === "in_hub" ? "rgba(245,158,11,0.5)" : "rgba(100,116,139,0.25)";
      ctx.fill();
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 1.8;
      ctx.stroke();
    } else {
      ctx.fillStyle = hexToRgba(col, activeNodes ? 0.16 : 0.06);
      ctx.fill();
      ctx.strokeStyle = hexToRgba(col, activeNodes ? 0.65 : 0.28);
      ctx.lineWidth = 0.7;
      ctx.stroke();
    }
  }

  for (const idx of drawList) {
    const isFocus = idx === focusIdx;
    const apx = vp.toX(ax[idx]);
    const apy = vp.toY(ay[idx]);
    ctx.beginPath();
    ctx.arc(apx, apy, isFocus ? 5.5 : (activeNodes ? 3.0 : 1.7), 0, 2 * Math.PI);
    ctx.fillStyle = isFocus ? "#f59e0b" : PALETTE[idx % PALETTE.length];
    ctx.fill();
    if (isFocus) {
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 1.3;
      ctx.stroke();
    }
  }

  return vp;
}

export function renderRadiusDegreeScatter(canvas, tw, selectedIdx, xAxisLabel = "Out-degree (log10(deg+ + 1))") {
  const { ctx, w, h } = prepareCanvas(canvas);
  const padL = 48, padR = 18, padT = 18, padB = 42;
  const plotW = Math.max(w - padL - padR, 40);
  const plotH = Math.max(h - padT - padB, 40);

  const maxDeg = Math.max(...tw.out_degrees, 1);
  const maxR = Math.max(...tw.radii, 0.1);
  const logMaxX = Math.log10(maxDeg + 1);

  const toX = (deg) => padL + (Math.log10(deg + 1) / logMaxX) * plotW;
  const toY = (rad) => padT + (1 - rad / (maxR * 1.05)) * plotH;

  ctx.strokeStyle = "#e2e8f0";
  ctx.fillStyle = "#64748b";
  ctx.font = "10.5px -apple-system, BlinkMacSystemFont, sans-serif";

  for (const dTick of [0, 1, 3, 10, 30, maxDeg]) {
    if (dTick > maxDeg) continue;
    const px = toX(dTick);
    ctx.beginPath();
    ctx.moveTo(px, padT);
    ctx.lineTo(px, padT + plotH);
    ctx.stroke();
    ctx.fillText(String(dTick), px - 5, padT + plotH + 15);
  }

  const rStep = niceStep(maxR);
  for (let rv = 0; rv <= maxR * 1.05; rv += rStep) {
    const py = toY(rv);
    ctx.beginPath();
    ctx.moveTo(padL, py);
    ctx.lineTo(padL + plotW, py);
    ctx.stroke();
    ctx.fillText(rv.toFixed(2), 8, py + 3);
  }

  const screenPts = [];
  for (let i = 0; i < tw.n_nodes; i++) {
    const px = toX(tw.out_degrees[i]);
    const py = toY(tw.radii[i]);
    screenPts.push([px, py]);
    const isSel = i === selectedIdx;
    ctx.beginPath();
    ctx.arc(px, py, isSel ? 5.5 : 2.5, 0, 2 * Math.PI);
    ctx.fillStyle = isSel ? "#dc2626" : "rgba(43,92,143,0.45)";
    ctx.fill();
  }

  ctx.fillStyle = "#334155";
  ctx.textAlign = "center";
  ctx.fillText(xAxisLabel, padL + plotW / 2, h - 7);
  ctx.textAlign = "start";
  return screenPts;
}
