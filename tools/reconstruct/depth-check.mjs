// Depth-map accuracy against scene points: for each reference, the sweep depth at
// every grid sample that a sparse point projects onto is compared with the point's depth.
// Usage: node tools/reconstruct/depth-check.mjs <capture.json> <points.ply> [run.mjs-style options as JSON]
import { readFile } from 'node:fs/promises';
import { loadDataset } from './dataset.mjs';
import { parsePlyPoints } from './calibration.mjs';
import { reconstruct } from './surface.mjs';
import { selectSupport } from './multiview.mjs';

const [capture, ply, json = '{}'] = process.argv.slice(2);
const opts = JSON.parse(json);
const { views } = await loadDataset(capture, { maxSide: opts.maxSide ?? 4096 });
const pts = parsePlyPoints(await readFile(ply));
const train = views.filter(v => v.split === 'train'), refs = (opts.refs ?? [0, 10, 20]).map(i => train[i]);
const rows = [];
for (const ref of refs) {
  const support = selectSupport(train, ref, opts.supportLimit ?? 6, { mode: opts.supportMode ?? 'nearest', near: ref.depthRange.near, far: ref.depthRange.far });
  const t0 = performance.now();
  const r = reconstruct([ref, ...support], { ...opts, reference: ref.id, bestSupport: true, near: ref.depthRange.near, far: ref.depthRange.far });
  const ms = performance.now() - t0, step = r.xs[1] - r.xs[0], errs = [];
  for (let i = 0; i < pts.length; i += 3) {
    const X = [pts[i], pts[i+1], pts[i+2]], R = ref.R, t = ref.t;
    const z = R[6]*X[0] + R[7]*X[1] + R[8]*X[2] + t[2];
    if (!(z > 0)) continue;
    const x = ref.fx*(R[0]*X[0] + R[1]*X[1] + R[2]*X[2] + t[0])/z + ref.cx, y = ref.fy*(R[3]*X[0] + R[4]*X[1] + R[5]*X[2] + t[1])/z + ref.cy;
    const gx = Math.round((x - r.xs[0]) / step), gy = Math.round((y - r.ys[0]) / step);
    if (gx < 0 || gy < 0 || gx >= r.xs.length || gy >= r.ys.length) continue;
    const d = r.depths[gy * r.xs.length + gx];
    errs.push(d > 0 ? Math.abs(d - z) / z : NaN);
  }
  const valid = errs.filter(Number.isFinite).sort((a, b) => a - b), q = p => valid[Math.floor(p * (valid.length - 1))];
  rows.push({ ref: ref.id, support: support.map(v => v.id).join(' '), points: errs.length, accepted: valid.length,
    within2pct: +(valid.filter(e => e < 0.02).length / Math.max(1, valid.length) * 100).toFixed(1),
    medianRelErr: +(q(0.5) ?? NaN).toFixed(4), p90RelErr: +(q(0.9) ?? NaN).toFixed(4), seconds: +(ms / 1000).toFixed(1) });
}
console.table(rows);
