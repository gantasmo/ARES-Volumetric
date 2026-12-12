/** Continuous-surface reconstruction for ARES: one mesh and one baked atlas.
 *
 * 1. Plane-sweep depth maps for many reference views (surface.mjs).
 * 2. Each depth sample is kept when another reference's depth map agrees.
 * 3. Kept depths are fused into a sparse signed-distance field. The field is a
 *    working structure in memory; the output is a triangle mesh.
 * 4. Surface nets extract one connected mesh from the field's zero crossing.
 * 5. Triangles are grouped into charts by dominant normal axis, each chart is
 *    projected onto its axis plane, and the charts are shelf-packed into one atlas.
 * 6. Every atlas texel is coloured from the training views that see its surface
 *    point, using a per-view depth buffer of the fused mesh for visibility.
 * Cameras use the conventions of surface.mjs (OpenCV world-to-camera). The
 * returned frame is in ARES axes (x, -y, -z) like the other reconstructors.
 */
import { reconstruct, unproject, project, validateViews, sample } from './surface.mjs';
import { selectSupport } from './multiview.mjs';

const OFF = 65536, SPAN = 131072;
const key = (x, y, z) => ((x + OFF) * SPAN + (y + OFF)) * SPAN + (z + OFF);

function median(values) {
  const s = Float64Array.from(values).sort();
  return s.length ? s[s.length >> 1] : NaN;
}

function depthLookup(seed, X) {
  const q = project(seed.reference, X);
  if (!q) return null;
  const step = seed.xs[1] - seed.xs[0];
  const gx = Math.round((q[0] - seed.xs[0]) / step), gy = Math.round((q[1] - seed.ys[0]) / step);
  if (gx < 0 || gy < 0 || gx >= seed.xs.length || gy >= seed.ys.length) return null;
  const d = seed.depths[gy * seed.xs.length + gx];
  return d > 0 ? { depth: d, predicted: q[2] } : null;
}

/** Sparse signed-distance field: voxel centres on an integer lattice of size `voxel`. */
class SparseField {
  constructor(voxel) { this.voxel = voxel; this.index = new Map(); this.d = []; this.w = []; }
  slot(x, y, z) {
    const k = key(x, y, z);
    let i = this.index.get(k);
    if (i === undefined) { i = this.d.length; this.index.set(k, i); this.d.push(0); this.w.push(0); }
    return i;
  }
  get(x, y, z) { const i = this.index.get(key(x, y, z)); return i === undefined || this.w[i] <= 0 ? null : this.d[i]; }
}

function allocateBand(field, seeds, truncation) {
  const v = field.voxel;
  for (const seed of seeds) {
    const ref = seed.reference;
    for (let gy = 0; gy < seed.ys.length; gy++) for (let gx = 0; gx < seed.xs.length; gx++) {
      const z = seed.depths[gy * seed.xs.length + gx];
      if (!(z > 0)) continue;
      const x = seed.xs[gx], y = seed.ys[gy];
      for (let t = z - truncation; t <= z + truncation; t += v * 0.5) {
        const p = unproject(ref, x, y, t);
        const cx = Math.round(p[0] / v), cy = Math.round(p[1] / v), cz = Math.round(p[2] / v);
        for (let dz = -1; dz <= 1; dz++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) field.slot(cx + dx, cy + dy, cz + dz);
      }
    }
  }
}

function integrate(field, seeds, truncation) {
  const v = field.voxel;
  for (const [k, i] of field.index) {
    const z0 = k % SPAN - OFF, y0 = Math.floor(k / SPAN) % SPAN - OFF, x0 = Math.floor(k / SPAN / SPAN) - OFF;
    const X = [x0 * v, y0 * v, z0 * v];
    let sum = 0, weight = 0;
    for (const seed of seeds) {
      const hit = depthLookup(seed, X);
      if (!hit) continue;
      const sdf = hit.depth - hit.predicted;
      if (sdf < -truncation) continue;
      sum += Math.min(1, sdf / truncation); weight += 1;
    }
    if (weight > 0) { field.d[i] = sum / weight; field.w[i] = weight; }
  }
}

/** Surface nets: one vertex per sign-changing cube, one quad per sign-changing lattice edge. */
function surfaceNets(field) {
  const v = field.voxel, verts = new Map(), positions = [], indices = [];
  const corner = [[0,0,0],[1,0,0],[0,1,0],[1,1,0],[0,0,1],[1,0,1],[0,1,1],[1,1,1]];
  const edges = [[0,1],[2,3],[4,5],[6,7],[0,2],[1,3],[4,6],[5,7],[0,4],[1,5],[2,6],[3,7]];
  const cubeVertex = (x, y, z) => {
    const k = key(x, y, z);
    if (verts.has(k)) return verts.get(k);
    const ds = corner.map(([a, b, c]) => field.get(x + a, y + b, z + c));
    if (ds.some(d => d === null)) { verts.set(k, -1); return -1; }
    let sx = 0, sy = 0, sz = 0, n = 0;
    for (const [a, b] of edges) {
      const da = ds[a], db = ds[b];
      if ((da < 0) === (db < 0)) continue;
      const t = da / (da - db), ca = corner[a], cb = corner[b];
      sx += ca[0] + t * (cb[0] - ca[0]); sy += ca[1] + t * (cb[1] - ca[1]); sz += ca[2] + t * (cb[2] - ca[2]); n++;
    }
    if (!n) { verts.set(k, -1); return -1; }
    const id = positions.length / 3;
    positions.push((x + sx / n) * v, (y + sy / n) * v, (z + sz / n) * v);
    verts.set(k, id);
    return id;
  };
  const quad = (a, b, c, d, flip) => {
    if (a < 0 || b < 0 || c < 0 || d < 0) return;
    if (flip) indices.push(a, c, b, a, d, c); else indices.push(a, b, c, a, c, d);
  };
  for (const [k] of field.index) {
    const z = k % SPAN - OFF, y = Math.floor(k / SPAN) % SPAN - OFF, x = Math.floor(k / SPAN / SPAN) - OFF;
    const d0 = field.get(x, y, z);
    if (d0 === null) continue;
    // Edge along +x is shared by the cubes at (x, y-1..y, z-1..z), and so on.
    const dx = field.get(x + 1, y, z);
    if (dx !== null && (d0 < 0) !== (dx < 0))
      quad(cubeVertex(x, y - 1, z - 1), cubeVertex(x, y, z - 1), cubeVertex(x, y, z), cubeVertex(x, y - 1, z), d0 < 0);
    const dy = field.get(x, y + 1, z);
    if (dy !== null && (d0 < 0) !== (dy < 0))
      quad(cubeVertex(x - 1, y, z - 1), cubeVertex(x - 1, y, z), cubeVertex(x, y, z), cubeVertex(x, y, z - 1), d0 < 0);
    const dz = field.get(x, y, z + 1);
    if (dz !== null && (d0 < 0) !== (dz < 0))
      quad(cubeVertex(x - 1, y - 1, z), cubeVertex(x, y - 1, z), cubeVertex(x, y, z), cubeVertex(x - 1, y, z), d0 < 0);
  }
  return { positions: Float64Array.from(positions), indices: Uint32Array.from(indices) };
}

/** Orients every triangle so its normal points to the positive (observed free-space) side. */
function orientToCameras(mesh, field) {
  const P = mesh.positions, I = mesh.indices, v = field.voxel;
  for (let t = 0; t < I.length; t += 3) {
    const a = I[t] * 3, b = I[t+1] * 3, c = I[t+2] * 3;
    const ux = P[b]-P[a], uy = P[b+1]-P[a+1], uz = P[b+2]-P[a+2], wx = P[c]-P[a], wy = P[c+1]-P[a+1], wz = P[c+2]-P[a+2];
    const n = [uy*wz - uz*wy, uz*wx - ux*wz, ux*wy - uy*wx], len = Math.hypot(...n);
    if (!(len > 0)) continue;
    const m = [(P[a]+P[b]+P[c])/3, (P[a+1]+P[b+1]+P[c+1])/3, (P[a+2]+P[b+2]+P[c+2])/3];
    const at = (p) => field.get(Math.round(p[0]/v), Math.round(p[1]/v), Math.round(p[2]/v));
    const ahead = at(m.map((x, i) => x + n[i] / len * v)), behind = at(m.map((x, i) => x - n[i] / len * v));
    if (ahead !== null && behind !== null && ahead < behind) { const s = I[t+1]; I[t+1] = I[t+2]; I[t+2] = s; }
  }
}

function dropSmallComponents(mesh, minTriangles) {
  const I = mesh.indices, n = mesh.positions.length / 3, parent = Int32Array.from({ length: n }, (_, i) => i);
  const find = (x) => { while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
  for (let t = 0; t < I.length; t += 3) { const a = find(I[t]); parent[find(I[t+1])] = a; parent[find(I[t+2])] = a; }
  const size = new Map();
  for (let t = 0; t < I.length; t += 3) { const r = find(I[t]); size.set(r, (size.get(r) ?? 0) + 1); }
  const kept = [];
  for (let t = 0; t < I.length; t += 3) if (size.get(find(I[t])) >= minTriangles) kept.push(I[t], I[t+1], I[t+2]);
  return { positions: mesh.positions, indices: Uint32Array.from(kept), components: size.size, keptComponents: [...size.values()].filter(s => s >= minTriangles).length };
}

/** Rasterizes the mesh's camera depth into a view-sized buffer for visibility tests. */
function depthBuffer(positions, indices, view) {
  const { width, height } = view, depth = new Float32Array(width * height).fill(Infinity);
  const pts = [];
  for (let i = 0; i < positions.length; i += 3) pts.push(project(view, [positions[i], positions[i+1], positions[i+2]]));
  const edge = (a, b, x, y) => (b[0]-a[0])*(y-a[1]) - (b[1]-a[1])*(x-a[0]);
  for (let t = 0; t < indices.length; t += 3) {
    const p = [pts[indices[t]], pts[indices[t+1]], pts[indices[t+2]]];
    if (p.some(q => !q)) continue;
    const area = edge(p[0], p[1], p[2][0], p[2][1]);
    if (Math.abs(area) < 1e-12) continue;
    const x0 = Math.max(0, Math.ceil(Math.min(p[0][0], p[1][0], p[2][0]))), x1 = Math.min(width-1, Math.floor(Math.max(p[0][0], p[1][0], p[2][0])));
    const y0 = Math.max(0, Math.ceil(Math.min(p[0][1], p[1][1], p[2][1]))), y1 = Math.min(height-1, Math.floor(Math.max(p[0][1], p[1][1], p[2][1])));
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const b0 = edge(p[1], p[2], x, y) / area, b1 = edge(p[2], p[0], x, y) / area, b2 = edge(p[0], p[1], x, y) / area;
      if (b0 < -1e-7 || b1 < -1e-7 || b2 < -1e-7) continue;
      const z = 1 / (b0 / p[0][2] + b1 / p[1][2] + b2 / p[2][2]), i = y * width + x;
      if (z < depth[i]) depth[i] = z;
    }
  }
  return depth;
}

/** MaxRects (Best-Short-Side-Fit) 2D bin packer with optional 90° chart rotation. */
function packMaxRects(charts, maxW, maxH) {
  const free = [{ x: 0, y: 0, w: maxW, h: maxH }];
  let usedW = 0, usedH = 0;
  for (const c of charts) {
    let bestScore1 = Infinity, bestScore2 = Infinity, bestX = 0, bestY = 0, bestRot = false, found = false;
    for (let i = 0; i < free.length; i++) {
      const r = free[i];
      if (r.w >= c.w && r.h >= c.h) {
        const s1 = Math.min(r.w - c.w, r.h - c.h), s2 = Math.max(r.w - c.w, r.h - c.h);
        if (s1 < bestScore1 || (s1 === bestScore1 && s2 < bestScore2)) {
          bestScore1 = s1; bestScore2 = s2; bestX = r.x; bestY = r.y; bestRot = false; found = true;
        }
      }
      if (c.w !== c.h && r.w >= c.h && r.h >= c.w) {
        const s1 = Math.min(r.w - c.h, r.h - c.w), s2 = Math.max(r.w - c.h, r.h - c.w);
        if (s1 < bestScore1 || (s1 === bestScore1 && s2 < bestScore2)) {
          bestScore1 = s1; bestScore2 = s2; bestX = r.x; bestY = r.y; bestRot = true; found = true;
        }
      }
    }
    if (!found) return null;
    const pw = bestRot ? c.h : c.w, ph = bestRot ? c.w : c.h;
    c.ox = bestX; c.oy = bestY; c.rot = bestRot;
    if (bestX + pw > usedW) usedW = bestX + pw;
    if (bestY + ph > usedH) usedH = bestY + ph;
    // Split every free rectangle intersected by the placed chart.
    const next = [];
    for (let i = 0; i < free.length; i++) {
      const r = free[i];
      if (bestX >= r.x + r.w || bestX + pw <= r.x || bestY >= r.y + r.h || bestY + ph <= r.y) {
        next.push(r); continue;
      }
      if (bestX > r.x) next.push({ x: r.x, y: r.y, w: bestX - r.x, h: r.h });
      if (bestX + pw < r.x + r.w) next.push({ x: bestX + pw, y: r.y, w: (r.x + r.w) - (bestX + pw), h: r.h });
      if (bestY > r.y) next.push({ x: r.x, y: r.y, w: r.w, h: bestY - r.y });
      if (bestY + ph < r.y + r.h) next.push({ x: r.x, y: bestY + ph, w: r.w, h: (r.y + r.h) - (bestY + ph) });
    }
    // Prune free rectangles strictly contained inside another free rectangle (cap free-list growth).
    free.length = 0;
    for (let i = 0; i < next.length; i++) {
      const a = next[i];
      let contained = false;
      for (let j = 0; j < next.length; j++) {
        if (i === j) continue;
        const b = next[j];
        if (a.x >= b.x && a.y >= b.y && a.x + a.w <= b.x + b.w && a.y + a.h <= b.y + b.h) { contained = true; break; }
      }
      if (!contained) free.push(a);
    }
    // Keep free list bounded on extreme chart counts (>10k) without dropping large open space.
    if (free.length > 512) {
      free.sort((a, b) => (b.w * b.h) - (a.w * a.h));
      free.length = 512;
    }
  }
  return { width: Math.ceil(usedW / 4) * 4, height: Math.ceil(usedH / 4) * 4 };
}

/** Charts by smoothed normal, projected onto each chart's best-fit tangent plane + 2D OBB, MaxRects-packed. */
function buildAtlas(mesh, texel, pad, maxSize, { smoothing = 3, minChart = 24 } = {}) {
  const P = mesh.positions, I = mesh.indices, nt = I.length / 3, label = new Uint8Array(nt);
  const raw = new Float64Array(nt * 3);
  for (let t = 0; t < nt; t++) {
    const a = I[t*3]*3, b = I[t*3+1]*3, c = I[t*3+2]*3;
    const ux = P[b]-P[a], uy = P[b+1]-P[a+1], uz = P[b+2]-P[a+2], wx = P[c]-P[a], wy = P[c+1]-P[a+1], wz = P[c+2]-P[a+2];
    raw[t*3] = uy*wz - uz*wy; raw[t*3+1] = uz*wx - ux*wz; raw[t*3+2] = ux*wy - uy*wx;
  }
  // Edge adjacency: up to three neighbours per triangle.
  const nbr = new Int32Array(nt * 3).fill(-1), edgeOwner = new Map();
  for (let t = 0; t < nt; t++) for (let e = 0; e < 3; e++) {
    const a = I[t*3+e], b = I[t*3+(e+1)%3], k = a < b ? a * 4294967296 + b : b * 4294967296 + a;
    const prev = edgeOwner.get(k);
    if (prev === undefined) edgeOwner.set(k, t * 3 + e);
    else { const pt = Math.floor(prev / 3); nbr[t*3+e] = pt; nbr[prev] = t; }
  }
  // Area-weighted normal smoothing over edge neighbours keeps noisy surfaces in one chart.
  let sm = Float64Array.from(raw);
  for (let it = 0; it < smoothing; it++) {
    const next = Float64Array.from(sm);
    for (let t = 0; t < nt; t++) for (let e = 0; e < 3; e++) { const o = nbr[t*3+e]; if (o >= 0) for (let a = 0; a < 3; a++) next[t*3+a] += sm[o*3+a]; }
    sm = next;
  }
  const labelOf = (n) => { const ax = [Math.abs(n[0]), Math.abs(n[1]), Math.abs(n[2])], axis = ax[0] >= ax[1] && ax[0] >= ax[2] ? 0 : ax[1] >= ax[2] ? 1 : 2; return axis * 2 + (n[axis] < 0 ? 1 : 0); };
  for (let t = 0; t < nt; t++) label[t] = labelOf([sm[t*3], sm[t*3+1], sm[t*3+2]]);
  // Projection quality of triangle t onto the axis of label l (cosine between its own normal and the axis).
  const fits = (t, l) => { const axis = l >> 1, n = [raw[t*3], raw[t*3+1], raw[t*3+2]], len = Math.hypot(...n); return len > 0 && (l & 1 ? -1 : 1) * n[axis] / len >= 0.3; };
  const parent = Int32Array.from({ length: nt }, (_, i) => i), find = (x) => { while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
  const unite = () => {
    for (let t = 0; t < nt; t++) parent[t] = t;
    for (let t = 0; t < nt; t++) for (let e = 0; e < 3; e++) { const o = nbr[t*3+e]; if (o > t && label[o] === label[t]) parent[find(o)] = find(t); }
  };
  unite();
  // Small charts join a neighbouring chart when the projection onto its axis stays non-degenerate.
  for (let pass = 0; pass < 4; pass++) {
    const size = new Map();
    for (let t = 0; t < nt; t++) { const r = find(t); size.set(r, (size.get(r) ?? 0) + 1); }
    let changed = 0;
    for (let t = 0; t < nt; t++) {
      if (size.get(find(t)) >= minChart) continue;
      let best = -1, bestSize = 0;
      for (let e = 0; e < 3; e++) { const o = nbr[t*3+e]; if (o < 0 || label[o] === label[t]) continue; const sz = size.get(find(o)); if (sz > bestSize && fits(t, label[o])) { best = label[o]; bestSize = sz; } }
      if (best >= 0) { label[t] = best; changed++; }
    }
    unite();
    if (!changed) break;
  }
  const charts = new Map();
  for (let t = 0; t < nt; t++) { const r = find(t); if (!charts.has(r)) charts.set(r, []); charts.get(r).push(t); }
  // Best-fit tangent plane per chart + minimum-area 2D oriented bounding box (12 angle samples in [0, π/2)).
  const ANGLES = 12;
  const cosT = Float64Array.from({ length: ANGLES }, (_, i) => Math.cos((i * Math.PI) / (2 * ANGLES)));
  const sinT = Float64Array.from({ length: ANGLES }, (_, i) => Math.sin((i * Math.PI) / (2 * ANGLES)));
  const list = [...charts.values()].map(tris => {
    // Area-weighted mean normal for this chart.
    let nx = 0, ny = 0, nz = 0;
    for (const t of tris) { nx += raw[t*3]; ny += raw[t*3+1]; nz += raw[t*3+2]; }
    let nl = Math.hypot(nx, ny, nz);
    if (!(nl > 1e-12)) {
      const l = label[tris[0]], axis = l >> 1, sgn = l & 1 ? -1 : 1;
      nx = axis === 0 ? sgn : 0; ny = axis === 1 ? sgn : 0; nz = axis === 2 ? sgn : 0; nl = 1;
    } else { nx /= nl; ny /= nl; nz /= nl; }
    // Orthonormal tangent basis (tx, ty, tz) and (bx, by, bz) perpendicular to (nx, ny, nz).
    let ax = Math.abs(nx) < 0.8 ? 1 : 0, ay = Math.abs(nx) < 0.8 ? 0 : 1, az = 0;
    let tx = ay * nz - az * ny, ty = az * nx - ax * nz, tz = ax * ny - ay * nx;
    const tl = Math.hypot(tx, ty, tz) || 1;
    tx /= tl; ty /= tl; tz /= tl;
    const bx = ny * tz - nz * ty, by = nz * tx - nx * tz, bz = nx * ty - ny * tx;
    // Collect unique vertices for tight OBB orientation search.
    const uniq = new Set();
    for (const t of tris) { uniq.add(I[t*3]); uniq.add(I[t*3+1]); uniq.add(I[t*3+2]); }
    const u0 = new Float64Array(uniq.size), v0 = new Float64Array(uniq.size);
    let idx = 0;
    for (const vi of uniq) {
      const p = vi * 3, px = P[p], py = P[p+1], pz = P[p+2];
      u0[idx] = px * tx + py * ty + pz * tz;
      v0[idx] = px * bx + py * by + pz * bz;
      idx++;
    }
    // Pick the in-plane rotation that minimizes the quantized padded bounding-box area.
    let bestArea = Infinity, bestC = 1, bestS = 0, bestMinU = 0, bestMinV = 0, bestW = 1, bestH = 1;
    for (let a = 0; a < ANGLES; a++) {
      const c = cosT[a], s = sinT[a];
      let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
      for (let i = 0; i < u0.length; i++) {
        const pu = c * u0[i] + s * v0[i], pv = -s * u0[i] + c * v0[i];
        if (pu < minU) minU = pu; if (pu > maxU) maxU = pu;
        if (pv < minV) minV = pv; if (pv > maxV) maxV = pv;
      }
      const w = Math.ceil((maxU - minU) / texel) + 1 + 2 * pad;
      const h = Math.ceil((maxV - minV) / texel) + 1 + 2 * pad;
      const ar = w * h;
      if (ar < bestArea) { bestArea = ar; bestC = c; bestS = s; bestMinU = minU; bestMinV = minV; bestW = w; bestH = h; }
    }
    // Fold optimal in-plane rotation directly into the chart's 3D projection vectors.
    const ux = bestC * tx + bestS * bx, uy = bestC * ty + bestS * by, uz = bestC * tz + bestS * bz;
    const vx = -bestS * tx + bestC * bx, vy = -bestS * ty + bestC * by, vz = -bestS * tz + bestC * bz;
    return { tris, ux, uy, uz, vx, vy, vz, minU: bestMinU, minV: bestMinV, w: bestW, h: bestH, ox: 0, oy: 0, rot: false };
  });
  const area = list.reduce((s, c) => s + c.w * c.h, 0);
  const maxDim = Math.max(...list.map(c => Math.min(c.w, c.h)), ...list.map(c => Math.max(c.w, c.h)));
  if (maxDim > maxSize) return null;
  list.sort((a, b) => Math.max(b.w, b.h) - Math.max(a.w, a.h) || (b.w * b.h) - (a.w * a.h));
  // Pack into the tightest square-ish canvas using MaxRects Best-Short-Side-Fit.
  let width = 0, height = 0, packed = null;
  for (const mult of [1.06, 1.15, 1.28, 1.45, 1.7]) {
    const side = Math.min(maxSize, Math.max(64, Math.ceil(Math.max(maxDim, Math.sqrt(area * mult)) / 4) * 4));
    packed = packMaxRects(list, side, Math.min(maxSize, Math.ceil(side * 1.15 / 4) * 4));
    if (packed && packed.width <= maxSize && packed.height <= maxSize) { width = packed.width; height = packed.height; break; }
  }
  if (!packed) packed = packMaxRects(list, maxSize, maxSize);
  if (!packed || packed.width > maxSize || packed.height > maxSize) return null;
  width = packed.width; height = packed.height;
  // Vertices are duplicated per chart so each chart has its own UVs.
  const positions = [], uvs = [], indices = [], texTris = [];
  for (const c of list) {
    const local = new Map();
    for (const t of c.tris) {
      const tri = [];
      for (let e = 0; e < 3; e++) {
        const src = I[t*3+e];
        if (!local.has(src)) {
          const p = src * 3, id = positions.length / 3;
          const px = P[p], py = P[p+1], pz = P[p+2];
          positions.push(px, py, pz);
          const du = (px * c.ux + py * c.uy + pz * c.uz - c.minU) / texel;
          const dv = (px * c.vx + py * c.vy + pz * c.vz - c.minV) / texel;
          const ax = c.ox + pad + (c.rot ? dv : du) + 0.5;
          const ay = c.oy + pad + (c.rot ? du : dv) + 0.5;
          uvs.push(ax / width, ay / height);
          local.set(src, id);
        }
        tri.push(local.get(src));
      }
      indices.push(...tri); texTris.push(tri);
    }
  }
  return { width, height, positions: Float64Array.from(positions), uvs: Float64Array.from(uvs), indices: Uint32Array.from(indices), charts: list.length };
}

function bake(atlasMesh, views, maxDepthError) {
  const { width, height, positions: P, uvs: UV, indices: I } = atlasMesh;
  const rgb = new Float32Array(width * height * 3), wsum = new Float32Array(width * height);
  const buffers = views.map(v => depthBuffer(P, I, v));
  const edge = (a, b, x, y) => (b[0]-a[0])*(y-a[1]) - (b[1]-a[1])*(x-a[0]);
  for (let t = 0; t < I.length; t += 3) {
    const ids = [I[t], I[t+1], I[t+2]], tp = ids.map(i => [UV[i*2] * width, UV[i*2+1] * height]), wp = ids.map(i => [P[i*3], P[i*3+1], P[i*3+2]]);
    const area = edge(tp[0], tp[1], tp[2][0], tp[2][1]);
    if (Math.abs(area) < 1e-12) continue;
    const u1 = [wp[1][0]-wp[0][0], wp[1][1]-wp[0][1], wp[1][2]-wp[0][2]], u2 = [wp[2][0]-wp[0][0], wp[2][1]-wp[0][1], wp[2][2]-wp[0][2]];
    const n = [u1[1]*u2[2]-u1[2]*u2[1], u1[2]*u2[0]-u1[0]*u2[2], u1[0]*u2[1]-u1[1]*u2[0]], nl = Math.hypot(...n);
    const x0 = Math.max(0, Math.floor(Math.min(tp[0][0], tp[1][0], tp[2][0]) - 1)), x1 = Math.min(width-1, Math.ceil(Math.max(tp[0][0], tp[1][0], tp[2][0])));
    const y0 = Math.max(0, Math.floor(Math.min(tp[0][1], tp[1][1], tp[2][1]) - 1)), y1 = Math.min(height-1, Math.ceil(Math.max(tp[0][1], tp[1][1], tp[2][1])));
    for (let ty = y0; ty <= y1; ty++) for (let tx = x0; tx <= x1; tx++) {
      const cx = tx + 0.5, cy = ty + 0.5;
      const b0 = edge(tp[1], tp[2], cx, cy) / area, b1 = edge(tp[2], tp[0], cx, cy) / area, b2 = edge(tp[0], tp[1], cx, cy) / area;
      // Texels within one texel of the triangle are baked so seams stay filled.
      const slack = 1 / Math.sqrt(Math.abs(area));
      if (b0 < -slack || b1 < -slack || b2 < -slack) continue;
      const X = [0, 1, 2].map(a => b0 * wp[0][a] + b1 * wp[1][a] + b2 * wp[2][a]);
      const ti = ty * width + tx;
      for (let s = 0; s < views.length; s++) {
        const v = views[s], q = project(v, X);
        if (!q || q[0] < 0 || q[1] < 0 || q[0] > v.width - 1 || q[1] > v.height - 1) continue;
        const d = buffers[s][Math.round(q[1]) * v.width + Math.round(q[0])];
        if (!(Math.abs(d - q[2]) <= maxDepthError * q[2])) continue;
        const c = sample(v, q[0], q[1]);
        if (!c) continue;
        const C = [0, 1, 2].map(i => -(v.R[i]*v.t[0] + v.R[3+i]*v.t[1] + v.R[6+i]*v.t[2])), dir = X.map((x, i) => C[i] - x), dl = Math.hypot(...dir);
        const cos = nl > 0 ? Math.abs(dir[0]*n[0] + dir[1]*n[1] + dir[2]*n[2]) / (dl * nl) : 0;
        const w = cos * cos / (q[2] * q[2]);
        if (!(w > 0)) continue;
        // Keep only the closer of two writes per texel from neighbouring triangles.
        rgb[ti*3] += w * c[0]; rgb[ti*3+1] += w * c[1]; rgb[ti*3+2] += w * c[2]; wsum[ti] += w;
      }
    }
  }
  const out = new Uint8Array(width * height * 3), filled = new Uint8Array(width * height);
  for (let i = 0; i < width * height; i++) if (wsum[i] > 0) {
    filled[i] = 1;
    for (let c = 0; c < 3; c++) out[i*3+c] = Math.round(255 * Math.min(1, Math.max(0, rgb[i*3+c] / wsum[i])));
  }
  // Dilate colour into unfilled texels so bilinear lookups at chart borders stay clean.
  for (let pass = 0; pass < 4; pass++) {
    const next = filled.slice();
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const i = y * width + x;
      if (filled[i]) continue;
      let r = 0, g = 0, b = 0, n = 0;
      for (const [dx, dy] of [[1,0],[-1,0],[0,1],[0,-1]]) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
        const j = ny * width + nx;
        if (!filled[j]) continue;
        r += out[j*3]; g += out[j*3+1]; b += out[j*3+2]; n++;
      }
      if (n) { out[i*3] = Math.round(r/n); out[i*3+1] = Math.round(g/n); out[i*3+2] = Math.round(b/n); next[i] = 1; }
    }
    filled.set(next);
  }
  const coverage = wsum.reduce((n, w) => n + (w > 0 ? 1 : 0), 0) / (width * height);
  return { atlas: { width, height, rgb: out }, bakedTexels: coverage };
}

/** Plane-sweep depth maps for evenly spaced training references. */
export function computeDepthSeeds(views, options = {}) {
  validateViews(views);
  const { maxReferences = 16, supportLimit = 6 } = options;
  const train = views.filter(v => v.split === 'train'), count = Math.min(train.length, maxReferences);
  const refs = Array.from({ length: count }, (_, i) => train[Math.floor(i * train.length / count)]);
  const seeds = [], skipped = [];
  for (let i = 0; i < refs.length; i++) {
    const ref = refs[i], support = selectSupport(train, ref, supportLimit, { mode: options.supportMode ?? 'baseline',
      near: options.near ?? ref.depthRange?.near ?? 1, far: options.far ?? ref.depthRange?.far ?? 4 });
    options.onProgress?.({ stage: 'depth', index: i, total: refs.length, id: ref.id });
    if (support.length < 2) { skipped.push({ id: ref.id, reason: 'Insufficient support cameras' }); continue; }
    try {
      seeds.push(reconstruct([ref, ...support], { ...options, reference: ref.id, bestSupport: true,
        near: options.near ?? ref.depthRange?.near, far: options.far ?? ref.depthRange?.far }));
    } catch (error) {
      if (!error.message.startsWith('No supported surface triangles')) throw error;
      skipped.push({ id: ref.id, reason: error.message });
    }
  }
  if (seeds.length < 2) throw new Error('Fusion needs depth maps from at least two references');
  return { seeds, skipped };
}

export function reconstructFused(views, options = {}) {
  const { seeds, skipped } = options.seeds ?? computeDepthSeeds(views, options);
  return fuseSeeds(views, seeds, skipped, options);
}

/** Agreement filter, field fusion, surface extraction, charting and baking. */
export function fuseSeeds(views, seeds, skipped, options = {}) {
  const { consistency = 0.02, minAgree = 1, minComponent = 64, maxAtlas = 4096, pad = 2 } = options;
  const train = views.filter(v => v.split === 'train');
  // Cross-reference agreement filter.
  let kept = 0, dropped = 0;
  const filtered = seeds.map(seed => {
    const depths = new Float32Array(seed.depths.length), ref = seed.reference;
    for (let gy = 0; gy < seed.ys.length; gy++) for (let gx = 0; gx < seed.xs.length; gx++) {
      const id = gy * seed.xs.length + gx, z = seed.depths[id];
      if (!(z > 0)) continue;
      const X = unproject(ref, seed.xs[gx], seed.ys[gy], z);
      let agree = 0;
      for (const other of seeds) {
        if (other === seed) continue;
        const hit = depthLookup(other, X);
        if (hit && Math.abs(hit.depth - hit.predicted) <= consistency * hit.depth) agree++;
      }
      if (agree >= minAgree) { depths[id] = z; kept++; } else dropped++;
    }
    return { ...seed, depths };
  });
  options.onProgress?.({ stage: 'fuse' });
  const footprint = [];
  for (const s of filtered) {
    const zs = Array.from(s.depths).filter(z => z > 0);
    if (zs.length) footprint.push(median(zs) / s.reference.fx * (s.xs[1] - s.xs[0]));
  }
  const voxel = options.voxel ?? median(footprint), truncation = options.truncation ?? 3 * voxel;
  const field = new SparseField(voxel);
  allocateBand(field, filtered, truncation);
  integrate(field, filtered, truncation);
  options.onProgress?.({ stage: 'mesh' });
  let mesh = surfaceNets(field);
  orientToCameras(mesh, field);
  mesh = dropSmallComponents(mesh, minComponent);
  if (!mesh.indices.length) throw new Error('Fusion produced no surface; inspect depth agreement and voxel size');
  options.onProgress?.({ stage: 'atlas' });
  let texel = options.texel ?? voxel / 2, atlasMesh = null;
  for (let tries = 0; tries < 8 && !atlasMesh; tries++, texel *= 1.25) atlasMesh = buildAtlas(mesh, texel, pad, maxAtlas, { smoothing: options.chartSmoothing ?? 3, minChart: options.minChart ?? 24 });
  if (!atlasMesh) throw new Error('Atlas exceeds the maximum size');
  options.onProgress?.({ stage: 'bake' });
  const { atlas, bakedTexels } = bake(atlasMesh, train, options.bakeDepthError ?? 0.02);
  const n = atlasMesh.positions.length / 3, positions = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) { positions[i*3] = atlasMesh.positions[i*3]; positions[i*3+1] = -atlasMesh.positions[i*3+1]; positions[i*3+2] = -atlasMesh.positions[i*3+2]; }
  // Estimate scene world-up in ARES axes from mean training camera up (-R row 1 transformed by (x,-y,-z)).
  let upX = 0, upY = 0, upZ = 0;
  for (const v of train) { upX += -v.R[3]; upY += v.R[4]; upZ += v.R[5]; }
  const upLen = Math.hypot(upX, upY, upZ) || 1;
  const worldUp = [upX / upLen, upY / upLen, upZ / upLen];
  return {
    frame: { positions, uvs: Float32Array.from(atlasMesh.uvs), indices: atlasMesh.indices },
    atlas, reference: filtered[0].reference,
    stats: {
      attempted: seeds.reduce((s, x) => s + x.stats.attempted, 0), accepted: seeds.reduce((s, x) => s + x.stats.accepted, 0),
      agreementKept: kept, agreementDropped: dropped, voxel, truncation, texel, voxels: field.d.length,
      vertices: n, triangles: atlasMesh.indices.length / 3, components: mesh.components, keptComponents: mesh.keptComponents,
      charts: atlasMesh.charts, atlasWidth: atlas.width, atlasHeight: atlas.height, bakedTexels, worldUp,
      trainingViews: train.map(v => v.id), referenceViews: seeds.map(s => s.reference.id), skipped,
    },
  };
}
