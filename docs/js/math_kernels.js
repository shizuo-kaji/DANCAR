// Float64Array mathematical kernels for DANCAR, Disk Embedding, Algorithm 1, and Proposition 2.

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function softplus(x) {
  if (x > 20) return x;
  if (x < -20) return Math.exp(x);
  return Math.log1p(Math.exp(x));
}

function sigmoid(x) {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

function invSoftplus(y) {
  if (y > 20) return y;
  return Math.log(Math.expm1(Math.max(y, 1e-6)));
}

export class ArrangementOptimizer {
  constructor(nNodes, edges, mode = "dancar", seed = 7) {
    this.n = nNodes;
    this.mode = mode; // "dancar" | "disk"
    this.dagFactor = mode === "disk" ? 1.0 : 0.0;
    this.minRadius = 0.005;
    this.setEdges(edges);
    this.reset(seed);
  }

  setEdges(edges) {
    this.edges = edges.filter(([u, v]) => u !== v && u >= 0 && v >= 0 && u < this.n && v < this.n);
    this.adjMatrix = new Uint8Array(this.n * this.n);
    for (const [u, v] of this.edges) {
      this.adjMatrix[u * this.n + v] = 1;
    }
    this.nonEdges = [];
    for (let u = 0; u < this.n; u++) {
      for (let v = 0; v < this.n; v++) {
        if (u !== v && !this.adjMatrix[u * this.n + v]) {
          this.nonEdges.push([u, v]);
        }
      }
    }
  }

  reset(seed = 7) {
    const rng = mulberry32(seed);
    this.epoch = 0;
    this.cx = new Float64Array(this.n);
    this.cy = new Float64Array(this.n);
    this.ax = new Float64Array(this.n);
    this.ay = new Float64Array(this.n);
    this.rawR = new Float64Array(this.n);
    this.r = new Float64Array(this.n);

    const raw0 = invSoftplus(0.22 - this.minRadius);
    for (let i = 0; i < this.n; i++) {
      const x0 = (2 * rng() - 1) * 0.75;
      const y0 = (2 * rng() - 1) * 0.75;
      this.cx[i] = x0;
      this.cy[i] = y0;
      this.ax[i] = x0;
      this.ay[i] = y0;
      this.rawR[i] = raw0 + (rng() - 0.5) * 0.08;
      this.r[i] = this.minRadius + softplus(this.rawR[i]);
    }

    // Adam moment buffers: [cx, cy, ax, ay, rawR] -> 5 * n
    this.m = new Float64Array(5 * this.n);
    this.v = new Float64Array(5 * this.n);
    this.snapshots = [];
    this.history = [];
    this.recordSnapshot(0.0);
  }

  syncRadiiAndAnchors() {
    for (let i = 0; i < this.n; i++) {
      this.r[i] = this.minRadius + softplus(this.rawR[i]);
      if (this.mode === "disk") {
        this.ax[i] = this.cx[i];
        this.ay[i] = this.cy[i];
      }
    }
  }

  step(params) {
    const {
      lr = 0.04,
      margin = 0.05,
      lambdaNeg = 1.2,
      lambdaAnc = 1.5,
      lambdaRad = 0.0,
    } = params;

    const n = this.n;
    if (n === 0) return 0;

    this.syncRadiiAndAnchors();
    const gCx = new Float64Array(n);
    const gCy = new Float64Array(n);
    const gAx = new Float64Array(n);
    const gAy = new Float64Array(n);
    const gR = new Float64Array(n); // dL / dr_i

    const eps = 1e-10;
    const dag = this.dagFactor;
    let totalLoss = 0.0;

    // 1. Positive edges
    const mPos = this.edges.length;
    if (mPos > 0) {
      const invPos = 1.0 / mPos;
      for (let k = 0; k < mPos; k++) {
        const u = this.edges[k][0];
        const v = this.edges[k][1];
        const dx = this.cx[u] - this.ax[v];
        const dy = this.cy[u] - this.ay[v];
        const dist = Math.sqrt(dx * dx + dy * dy + eps);
        const viol = dist + dag * this.r[v] - this.r[u] + margin;
        if (viol > 0) {
          totalLoss += viol * invPos;
          const s = invPos / dist;
          gCx[u] += dx * s;
          gCy[u] += dy * s;
          gAx[v] -= dx * s;
          gAy[v] -= dy * s;
          gR[u] -= invPos;
          if (dag !== 0) gR[v] += dag * invPos;
        }
      }
    }

    // 2. Negative pairs (exact E^c for N <= 60, sampled slice for larger N)
    const mNegAll = this.nonEdges.length;
    if (mNegAll > 0 && lambdaNeg > 0) {
      const maxBatch = Math.min(mNegAll, 900);
      const stride = mNegAll <= maxBatch ? 1 : Math.floor(mNegAll / maxBatch);
      const offset = this.epoch % stride;
      let countNeg = 0;
      for (let idx = offset; idx < mNegAll && countNeg < maxBatch; idx += stride) {
        countNeg++;
      }
      const wNeg = lambdaNeg / Math.max(countNeg, 1);
      let c = 0;
      for (let idx = offset; idx < mNegAll && c < maxBatch; idx += stride, c++) {
        const u = this.nonEdges[idx][0];
        const v = this.nonEdges[idx][1];
        const dx = this.cx[u] - this.ax[v];
        const dy = this.cy[u] - this.ay[v];
        const dist = Math.sqrt(dx * dx + dy * dy + eps);
        const viol = this.r[u] - dag * this.r[v] - dist + margin;
        if (viol > 0) {
          totalLoss += viol * wNeg;
          const s = wNeg / dist;
          gCx[u] -= dx * s;
          gCy[u] -= dy * s;
          gAx[v] += dx * s;
          gAy[v] += dy * s;
          gR[u] += wNeg;
          if (dag !== 0) gR[v] -= dag * wNeg;
        }
      }
    }

    // 3. Anchor containment loss (DANCAR only)
    if (this.mode === "dancar" && lambdaAnc > 0) {
      const wAnc = lambdaAnc / n;
      for (let i = 0; i < n; i++) {
        const dx = this.cx[i] - this.ax[i];
        const dy = this.cy[i] - this.ay[i];
        const dist = Math.sqrt(dx * dx + dy * dy + eps);
        const viol = dist - this.r[i] + margin;
        if (viol > 0) {
          totalLoss += viol * wAnc;
          const s = wAnc / dist;
          gCx[i] += dx * s;
          gCy[i] += dy * s;
          gAx[i] -= dx * s;
          gAy[i] -= dy * s;
          gR[i] -= wAnc;
        }
      }
    }

    // 4. Optional uniform radius penalty
    if (lambdaRad > 0 && n > 1) {
      let rMax = -Infinity;
      let rMin = Infinity;
      let iMax = 0;
      let iMin = 0;
      for (let i = 0; i < n; i++) {
        if (this.r[i] > rMax) { rMax = this.r[i]; iMax = i; }
        if (this.r[i] < rMin) { rMin = this.r[i]; iMin = i; }
      }
      const diff = rMax - rMin;
      totalLoss += lambdaRad * diff * diff;
      gR[iMax] += 2 * lambdaRad * diff;
      gR[iMin] -= 2 * lambdaRad * diff;
    }

    if (this.mode === "disk") {
      for (let i = 0; i < n; i++) {
        gCx[i] += gAx[i];
        gCy[i] += gAy[i];
        gAx[i] = 0;
        gAy[i] = 0;
      }
    }

    // Convert dL/dr_i to dL/drawR_i via sigmoid(rawR_i)
    const grads = new Float64Array(5 * n);
    for (let i = 0; i < n; i++) {
      grads[i] = gCx[i];
      grads[n + i] = gCy[i];
      grads[2 * n + i] = gAx[i];
      grads[3 * n + i] = gAy[i];
      grads[4 * n + i] = gR[i] * sigmoid(this.rawR[i]);
    }

    // Adam update
    this.epoch += 1;
    const b1 = 0.9;
    const b2 = 0.999;
    const bc1 = 1 - Math.pow(b1, this.epoch);
    const bc2 = 1 - Math.pow(b2, this.epoch);

    const targets = [this.cx, this.cy, this.ax, this.ay, this.rawR];
    for (let block = 0; block < 5; block++) {
      if (this.mode === "disk" && (block === 2 || block === 3)) continue;
      const arr = targets[block];
      const base = block * n;
      for (let i = 0; i < n; i++) {
        const idx = base + i;
        const g = grads[idx];
        this.m[idx] = b1 * this.m[idx] + (1 - b1) * g;
        this.v[idx] = b2 * this.v[idx] + (1 - b2) * g * g;
        const mHat = this.m[idx] / bc1;
        const vHat = this.v[idx] / bc2;
        arr[i] -= (lr * mHat) / (Math.sqrt(vHat) + 1e-8);
      }
    }

    this.syncRadiiAndAnchors();
    if (this.epoch % 4 === 0 || this.epoch <= 10) {
      this.recordSnapshot(totalLoss);
    }
    return totalLoss;
  }

  evaluate() {
    const n = this.n;
    const dag = this.dagFactor;
    let tp = 0;
    let fp = 0;
    let fn = 0;
    const predEdges = [];

    for (let u = 0; u < n; u++) {
      for (let v = 0; v < n; v++) {
        if (u === v) continue;
        const dx = this.cx[u] - this.ax[v];
        const dy = this.cy[u] - this.ay[v];
        const dist = Math.hypot(dx, dy);
        const isPred = dist + dag * this.r[v] < this.r[u];
        const isTrue = this.adjMatrix[u * n + v] === 1;
        if (isPred) {
          predEdges.push([u, v]);
          if (isTrue) tp++;
          else fp++;
        } else if (isTrue) {
          fn++;
        }
      }
    }

    const totalPairs = Math.max(n * (n - 1), 1);
    const tn = Math.max(totalPairs - tp - fp - fn, 0);
    const precision = tp + fp > 0 ? tp / (tp + fp) : (this.edges.length === 0 ? 1 : 0);
    const recall = tp + fn > 0 ? tp / (tp + fn) : 1;
    const denom = 2 * tp + fp + fn;
    const f1 = denom > 0 ? (2 * tp) / denom : 1;

    let ancViol = 0;
    if (this.mode === "dancar") {
      for (let i = 0; i < n; i++) {
        if (Math.hypot(this.cx[i] - this.ax[i], this.cy[i] - this.ay[i]) > this.r[i] + 1e-7) {
          ancViol++;
        }
      }
    }

    return { tp, fp, fn, tn, precision, recall, f1, ancViol, predEdges };
  }

  recordSnapshot(lossVal) {
    const ev = this.evaluate();
    this.history.push({
      epoch: this.epoch,
      loss: lossVal,
      f1: ev.f1,
      precision: ev.precision,
      recall: ev.recall,
    });
    if (this.snapshots.length < 250) {
      this.snapshots.push({
        epoch: this.epoch,
        cx: Float64Array.from(this.cx),
        cy: Float64Array.from(this.cy),
        ax: Float64Array.from(this.ax),
        ay: Float64Array.from(this.ay),
        r: Float64Array.from(this.r),
      });
    }
  }

  restoreNearestSnapshot(targetEpoch) {
    if (!this.snapshots.length) return;
    let best = this.snapshots[0];
    let bestDiff = Math.abs(best.epoch - targetEpoch);
    for (const snap of this.snapshots) {
      const d = Math.abs(snap.epoch - targetEpoch);
      if (d < bestDiff) {
        best = snap;
        bestDiff = d;
      }
    }
    this.cx.set(best.cx);
    this.cy.set(best.cy);
    this.ax.set(best.ax);
    this.ay.set(best.ay);
    this.r.set(best.r);
    for (let i = 0; i < this.n; i++) {
      this.rawR[i] = invSoftplus(Math.max(this.r[i] - this.minRadius, 1e-5));
    }
  }

  setRadiusDirect(idx, newR) {
    const clamped = Math.max(newR, this.minRadius + 1e-4);
    this.r[idx] = clamped;
    this.rawR[idx] = invSoftplus(clamped - this.minRadius);
  }
}

// Paper Proposition 1 / Algorithm 1: Exact O(|V|) R^2 Tree Embedding
export function embedTreeExact(branching = 3, depth = 3) {
  const edges = [];
  const children = [[]];
  let nxt = 1;
  let frontier = [0];
  for (let d = 0; d < depth; d++) {
    const nextF = [];
    for (const u of frontier) {
      for (let b = 0; b < branching; b++) {
        const v = nxt++;
        children[u].push(v);
        children.push([]);
        edges.push([u, v]);
        nextF.push(v);
      }
    }
    frontier = nextF;
  }

  const V = nxt;
  const cx = new Float64Array(V);
  const cy = new Float64Array(V);
  const r = new Float64Array(V);
  const theta = new Float64Array(V);
  r[0] = 1.0;

  const alpha = -((branching - 1) * Math.PI) / (2 * branching);
  const p = Math.cos(alpha);
  const q = Math.cos(2 * alpha);
  const t = (Math.sqrt((p + q) * (p + q) + 4 * p) - p + q) / (2 * (q + 1));
  const k = 1.0 / Math.sqrt(1 + t * t);
  const stepAngle = Math.PI / branching;

  const queue = [0];
  while (queue.length > 0) {
    const u = queue.shift();
    let phi = alpha;
    for (const v of children[u]) {
      theta[v] = theta[u] + phi;
      cx[v] = cx[u] + r[u] * k * Math.cos(theta[v]);
      cy[v] = cy[u] + r[u] * k * Math.sin(theta[v]);
      r[v] = t * r[u];
      queue.push(v);
      phi += stepAngle;
    }
  }

  return {
    n: V,
    nodes: Array.from({ length: V }, (_, i) => String(i)),
    edges,
    cx,
    cy,
    ax: Float64Array.from(cx),
    ay: Float64Array.from(cy),
    r,
    t,
    k,
  };
}

// Paper Proposition 2: Exact Poincaré Ball -> Euclidean DANCAR Conversion
export function poincareDistance(x1, y1, x2, y2) {
  const n1 = x1 * x1 + y1 * y1;
  const n2 = x2 * x2 + y2 * y2;
  const d2 = (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2);
  const denom = Math.max((1 - n1) * (1 - n2), 1e-12);
  return Math.acosh(Math.max(1 + (2 * d2) / denom, 1.0));
}

export function poincareToDancar(points, rHyp) {
  const n = points.length;
  const cx = new Float64Array(n);
  const cy = new Float64Array(n);
  const ax = new Float64Array(n);
  const ay = new Float64Array(n);
  const r = new Float64Array(n);

  const coshTerm = 0.5 * (Math.cosh(rHyp) - 1.0);
  for (let i = 0; i < n; i++) {
    const px = points[i][0];
    const py = points[i][1];
    const norm2 = Math.min(px * px + py * py, 0.995);
    const kv = coshTerm * (1.0 - norm2);
    const kp1 = kv + 1.0;
    cx[i] = px / kp1;
    cy[i] = py / kp1;
    ax[i] = px;
    ay[i] = py;
    r[i] = Math.sqrt((kv / kp1) * (1.0 - norm2 / kp1));
  }

  const edges = [];
  for (let u = 0; u < n; u++) {
    for (let v = 0; v < n; v++) {
      if (u === v) continue;
      if (Math.hypot(cx[u] - ax[v], cy[u] - ay[v]) <= r[u] + 1e-9) {
        edges.push([u, v]);
      }
    }
  }
  return { n, cx, cy, ax, ay, r, edges };
}

export function generatePoincareTreePoints(branching = 2, depth = 3) {
  const pts = [[0.0, 0.0]];
  let frontier = [{ idx: 0, angle0: 0, angle1: 2 * Math.PI, level: 0 }];
  const radiiLevels = [0.0, 0.45, 0.74, 0.88, 0.94];
  for (let d = 1; d <= depth; d++) {
    const nextF = [];
    const rad = radiiLevels[Math.min(d, radiiLevels.length - 1)];
    for (const item of frontier) {
      const span = (item.angle1 - item.angle0) / branching;
      for (let b = 0; b < branching; b++) {
        const a0 = item.angle0 + b * span;
        const a1 = a0 + span;
        const mid = 0.5 * (a0 + a1);
        const idx = pts.length;
        pts.push([rad * Math.cos(mid), rad * Math.sin(mid)]);
        nextF.push({ idx, angle0: a0, angle1: a1, level: d });
      }
    }
    frontier = nextF;
  }
  return pts;
}

export function generateSyntheticGraph(kind, nNodes, density = 0.25, seed = 42) {
  const n = Math.max(3, Math.min(40, nNodes));
  const nodes = Array.from({ length: n }, (_, i) => String(i));
  const edges = [];
  const rng = mulberry32(seed);

  if (kind === "cycle") {
    for (let i = 0; i < n; i++) edges.push([i, (i + 1) % n]);
  } else if (kind === "dag") {
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        if (rng() < density) edges.push([i, j]);
      }
    }
    if (edges.length === 0) edges.push([0, 1]);
  } else if (kind === "digraph") {
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (i !== j && rng() < density * 0.65) edges.push([i, j]);
      }
    }
    if (edges.length === 0) edges.push([0, 1], [1, 2], [2, 0]);
  } else if (kind === "bicycles") {
    const half = Math.max(3, Math.floor(n / 2));
    for (let i = 0; i < half; i++) edges.push([i, (i + 1) % half]);
    for (let i = half; i < n; i++) {
      const nxt = i + 1 < n ? i + 1 : half;
      edges.push([i, nxt]);
    }
    edges.push([half - 1, half]);
  }
  return { nodes, edges };
}

export function parseGraphText(text) {
  const rawLines = text.split(/\r?\n/);
  const firstActive = rawLines.find((l) => {
    const s = l.trim();
    return s && !s.startsWith("#") && !s.startsWith("%");
  });
  if (!firstActive) throw new Error("Empty graph file.");

  // Pajek .net support
  if (firstActive.toLowerCase().startsWith("*vertices")) {
    let sec = "";
    const idMap = new Map();
    const nodes = [];
    const pairs = [];
    for (const raw of rawLines) {
      const s = raw.trim();
      if (!s || s.startsWith("%") || s.startsWith("#")) continue;
      const low = s.toLowerCase();
      if (low.startsWith("*vertices")) { sec = "v"; continue; }
      if (low.startsWith("*arcs")) { sec = "a"; continue; }
      if (low.startsWith("*edges")) { sec = "e"; continue; }
      const parts = s.split(/\s+/);
      if (sec === "v") {
        const id = parseInt(parts[0], 10);
        const lbl = (parts[1] || String(id)).replace(/^["']|["']$/g, "");
        idMap.set(id, nodes.length);
        nodes.push(lbl);
      } else if ((sec === "a" || sec === "e") && parts.length >= 2) {
        const u = idMap.get(parseInt(parts[0], 10));
        const v = idMap.get(parseInt(parts[1], 10));
        if (u !== undefined && v !== undefined && u !== v) {
          pairs.push([u, v]);
          if (sec === "e") pairs.push([v, u]);
        }
      }
    }
    return deduplicateGraph(nodes, pairs);
  }

  // CSV chains or whitespace edge lists
  const labelSet = new Set();
  const rawChains = [];
  let lineIdx = 0;
  for (const raw of rawLines) {
    const s = raw.trim();
    if (!s || s.startsWith("#") || s.startsWith("%")) continue;
    const toks = (s.includes(",") ? s.split(",") : s.split(/\s+/))
      .map((t) => t.trim().replace(/^["']|["']$/g, ""))
      .filter(Boolean);
    if (!toks.length) continue;
    if (lineIdx === 0 && toks.length >= 2) {
      const h0 = toks[0].toLowerCase();
      const h1 = toks[1].toLowerCase();
      if (["source", "src", "u", "from", "head"].includes(h0) && ["target", "dst", "v", "to", "tail"].includes(h1)) {
        lineIdx++;
        continue;
      }
    }
    lineIdx++;
    for (const t of toks) labelSet.add(t);
    rawChains.push(toks);
  }

  const nodes = Array.from(labelSet).sort((a, b) => {
    const na = Number(a);
    const nb = Number(b);
    if (Number.isInteger(na) && Number.isInteger(nb)) return na - nb;
    return a.localeCompare(b);
  });
  const nodeToIdx = new Map(nodes.map((lbl, i) => [lbl, i]));
  const pairs = [];
  for (const chain of rawChains) {
    for (let i = 0; i < chain.length - 1; i++) {
      const u = nodeToIdx.get(chain[i]);
      const v = nodeToIdx.get(chain[i + 1]);
      if (u !== v) pairs.push([u, v]);
    }
  }
  return deduplicateGraph(nodes, pairs);
}

function deduplicateGraph(nodes, pairs) {
  const seen = new Set();
  const edges = [];
  for (const [u, v] of pairs) {
    if (u === v) continue;
    const key = `${u}:${v}`;
    if (!seen.has(key)) {
      seen.add(key);
      edges.push([u, v]);
    }
  }
  return { nodes, edges };
}
