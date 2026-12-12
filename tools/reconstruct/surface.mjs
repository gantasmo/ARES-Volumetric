/** MIT. Experimental image-to-surface reconstruction; no splat/NeRF intermediates.
 * Cameras: row-major world-to-camera R, translation t, OpenCV axes, pixel centres
 * at integer coordinates. Images: undistorted, opaque, display RGB uint8.
 */
export function validateViews(views) {
  if (!Array.isArray(views) || views.length < 3) throw new Error('Need at least three calibrated views');
  const ids = new Set();
  for (const v of views) {
    if (typeof v.id !== 'string' || !v.id || ids.has(v.id)) throw new Error('View IDs must be unique strings');
    ids.add(v.id);
    if (!['train', 'test'].includes(v.split)) throw new Error(`${v.id}: split must be train or test`);
    if (![v.width, v.height].every(n => Number.isInteger(n) && n >= 8 && n <= 4096)) throw new Error(`${v.id}: invalid dimensions`);
    if (!(v.rgb instanceof Uint8Array) || v.rgb.length !== v.width * v.height * 3) throw new Error(`${v.id}: invalid RGB byte count`);
    if (v.mask && (!(v.mask instanceof Uint8Array) || v.mask.length !== v.width*v.height)) throw new Error(`${v.id}: invalid validity mask`);
    if (![v.fx, v.fy].every(n => Number.isFinite(n) && n > 0) || ![v.cx, v.cy].every(Number.isFinite)) throw new Error(`${v.id}: invalid intrinsics`);
    if (!Array.isArray(v.R) || v.R.length !== 9 || !Array.isArray(v.t) || v.t.length !== 3 || ![...v.R, ...v.t].every(Number.isFinite)) throw new Error(`${v.id}: invalid pose`);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
      const dot = v.R[i * 3] * v.R[j * 3] + v.R[i * 3 + 1] * v.R[j * 3 + 1] + v.R[i * 3 + 2] * v.R[j * 3 + 2];
      if (Math.abs(dot - +(i === j)) > 1e-5) throw new Error(`${v.id}: R must be orthonormal`);
    }
    const r = v.R;
    const det = r[0] * (r[4] * r[8] - r[5] * r[7]) - r[1] * (r[3] * r[8] - r[5] * r[6]) + r[2] * (r[3] * r[7] - r[4] * r[6]);
    if (Math.abs(det - 1) > 1e-5) throw new Error(`${v.id}: R must be a proper rotation`);
  }
  if (views.filter(v => v.split === 'train').length < 3) throw new Error('Need at least three training views');
}

export function cameraPoint(v, p) {
  return [0, 1, 2].map(i => v.R[i * 3] * p[0] + v.R[i * 3 + 1] * p[1] + v.R[i * 3 + 2] * p[2] + v.t[i]);
}
export function unproject(v, x, y, z) {
  const p = [(x - v.cx) * z / v.fx - v.t[0], (y - v.cy) * z / v.fy - v.t[1], z - v.t[2]];
  return [0, 1, 2].map(i => v.R[i] * p[0] + v.R[3 + i] * p[1] + v.R[6 + i] * p[2]);
}
export function project(v, p) {
  const q = cameraPoint(v, p);
  return q[2] > 1e-6 ? [v.fx * q[0] / q[2] + v.cx, v.fy * q[1] / q[2] + v.cy, q[2]] : null;
}
export function sample(v, x, y) {
  if (x < 0 || y < 0 || x > v.width - 1 || y > v.height - 1) return null;
  const x0 = Math.floor(x), y0 = Math.floor(y), x1 = Math.min(x0 + 1, v.width - 1), y1 = Math.min(y0 + 1, v.height - 1);
  if(v.mask && [y0*v.width+x0,y0*v.width+x1,y1*v.width+x0,y1*v.width+x1].some(i=>!v.mask[i]))return null;
  const a = x - x0, b = y - y0;
  return [0, 1, 2].map(c => ((1-a)*(1-b)*v.rgb[(y0*v.width+x0)*3+c] + a*(1-b)*v.rgb[(y0*v.width+x1)*3+c] + (1-a)*b*v.rgb[(y1*v.width+x0)*3+c] + a*b*v.rgb[(y1*v.width+x1)*3+c]) / 255);
}

/** Float copies of a view's channels and luminance, cached on the view object. */
function planes32(v) {
  if (v._planes) return v._planes;
  const n = v.width * v.height, rgb = new Float32Array(n * 3), gray = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const r = v.rgb[i*3] / 255, g = v.rgb[i*3+1] / 255, b = v.rgb[i*3+2] / 255;
    rgb[i*3] = r; rgb[i*3+1] = g; rgb[i*3+2] = b; gray[i] = 0.299*r + 0.587*g + 0.114*b;
  }
  Object.defineProperty(v, '_planes', { value: { rgb, gray }, enumerable: false });
  return v._planes;
}

/** Bilinear sample with the same validity rule as sample(): all four taps inside and unmasked. */
function bilinear(v, buf, channels, x, y, out) {
  if (x < 0 || y < 0 || x > v.width - 1 || y > v.height - 1) return false;
  const w = v.width, x0 = Math.floor(x), y0 = Math.floor(y), x1 = Math.min(x0 + 1, w - 1), y1 = Math.min(y0 + 1, v.height - 1);
  const i00 = y0*w+x0, i01 = y0*w+x1, i10 = y1*w+x0, i11 = y1*w+x1;
  if (v.mask && (!v.mask[i00] || !v.mask[i01] || !v.mask[i10] || !v.mask[i11])) return false;
  const a = x - x0, b = y - y0, w00 = (1-a)*(1-b), w01 = a*(1-b), w10 = (1-a)*b, w11 = a*b;
  for (let c = 0; c < channels; c++) out[c] = w00*buf[i00*channels+c] + w01*buf[i01*channels+c] + w10*buf[i10*channels+c] + w11*buf[i11*channels+c];
  return true;
}

/** Plane sweep over inverse depth for one reference and its support views.
 * Each reference pixel's ray is X(z) = C + z·d, so a support camera sees it at
 * a + z·b with a = R_s·C + t_s and b = R_s·d: no per-sample matrix products.
 * cost 'ssd': mean squared RGB difference (the original measure).
 * cost 'zncc': 1 − zero-mean normalized cross-correlation of luminance, which
 *   is invariant to gain and offset between exposures.
 * bestSupport k > 0 averages the k lowest per-view costs, otherwise all valid views.
 * uniqueness u < 1 requires best ≤ u · (best cost outside ±2 planes of the best).
 * subpixel fits a parabola through the three costs around the best plane.
 */
export function sweepDepths(ref, support, xs, ys, o) {
  const { near, far, planes, patch, minVariance, cost: kind, bestSupport, uniqueness, subpixel } = o;
  const coarseStride = Math.max(1, Math.min(Math.floor((planes - 1) / 4) || 1, Math.round(o.coarseStride ?? 1)));
  if (!['ssd', 'zncc'].includes(kind)) throw new Error('cost must be ssd or zncc');
  const zncc = kind === 'zncc', channels = zncc ? 1 : 3;
  const refBuf = zncc ? planes32(ref).gray : planes32(ref).rgb, refRgb = planes32(ref).rgb;
  const n = xs.length * ys.length, side = 2*patch + 1, count = side * side;
  const depth = new Float32Array(n), cost = new Float32Array(n).fill(Infinity), interior = new Uint8Array(n), unique = new Uint8Array(n);
  const Rr = ref.R, C = [0, 1, 2].map(i => -(Rr[i]*ref.t[0] + Rr[3+i]*ref.t[1] + Rr[6+i]*ref.t[2]));
  const sup = support.map(v => {
    const R = v.R, M = new Float64Array(9);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) M[i*3+j] = R[i*3]*Rr[j*3] + R[i*3+1]*Rr[j*3+1] + R[i*3+2]*Rr[j*3+2];
    const a = [0, 1, 2].map(i => R[i*3]*C[0] + R[i*3+1]*C[1] + R[i*3+2]*C[2] + v.t[i]);
    return { v, M, a0: a[0], a1: a[1], a2: a[2], buf: zncc ? planes32(v).gray : planes32(v).rgb };
  });
  const invz = new Float64Array(planes), zTable = new Float64Array(planes);
  for (let k = 0; k < planes; k++) { invz[k] = 1/far + k/(planes-1)*(1/near - 1/far); zTable[k] = 1 / invz[k]; }
  const refPatch = new Float64Array(count * channels), refCentered = new Float64Array(count);
  const tmp = new Float64Array(3), tmp2 = new Float64Array(3);
  const numSup = sup.length;
  // Hoisted ray directions M_s * [u0, v0, 1] per support view and patch tap: independent of depth z.
  const bx = new Float64Array(numSup * count), by = new Float64Array(numSup * count), bz = new Float64Array(numSup * count);
  const u0Arr = new Float64Array(count), v0Arr = new Float64Array(count);
  const hyp = new Float64Array(planes), viewCosts = new Float64Array(numSup);

  // Evaluate one depth hypothesis plane k for the current pixel's hoisted ray tables.
  const evalPlane = (k, refNorm) => {
    const z = zTable[k];
    let nv = 0;
    for (let s = 0; s < numSup; s++) {
      const { v, a0, a1, a2, buf } = sup[s];
      const w = v.width, h = v.height, wm1 = w - 1, hm1 = h - 1;
      const fx = v.fx, fy = v.fy, cx = v.cx, cy = v.cy, mask = v.mask;
      const base = s * count;
      let valid = true;
      if (zncc) {
        let sx = 0, sxx = 0, sxy = 0;
        for (let p = 0; p < count; p++) {
          const qz = a2 + z * bz[base + p];
          if (!(qz > 1e-6)) { valid = false; break; }
          const invQz = 1 / qz;
          const px = fx * (a0 + z * bx[base + p]) * invQz + cx;
          const py = fy * (a1 + z * by[base + p]) * invQz + cy;
          if (px < 0 || py < 0 || px > wm1 || py > hm1) { valid = false; break; }
          const x0 = Math.floor(px), y0 = Math.floor(py);
          const x1 = x0 < wm1 ? x0 + 1 : wm1, y1 = y0 < hm1 ? y0 + 1 : hm1;
          const i00 = y0 * w + x0, i01 = y0 * w + x1, i10 = y1 * w + x0, i11 = y1 * w + x1;
          if (mask && (!mask[i00] || !mask[i01] || !mask[i10] || !mask[i11])) { valid = false; break; }
          const ax = px - x0, ay = py - y0;
          const s0 = (1 - ax) * (1 - ay) * buf[i00] + ax * (1 - ay) * buf[i01] + (1 - ax) * ay * buf[i10] + ax * ay * buf[i11];
          sx += s0; sxx += s0 * s0; sxy += s0 * refCentered[p];
        }
        if (!valid) continue;
        const varS = sxx - sx * sx / count;
        if (varS < 1e-10) continue;
        viewCosts[nv++] = 1 - sxy / (refNorm * Math.sqrt(varS));
      } else {
        let sum = 0;
        for (let p = 0; p < count; p++) {
          const qz = a2 + z * bz[base + p];
          if (!(qz > 1e-6)) { valid = false; break; }
          const invQz = 1 / qz;
          const px = fx * (a0 + z * bx[base + p]) * invQz + cx;
          const py = fy * (a1 + z * by[base + p]) * invQz + cy;
          if (px < 0 || py < 0 || px > wm1 || py > hm1) { valid = false; break; }
          const x0 = Math.floor(px), y0 = Math.floor(py);
          const x1 = x0 < wm1 ? x0 + 1 : wm1, y1 = y0 < hm1 ? y0 + 1 : hm1;
          const i00 = y0 * w + x0, i01 = y0 * w + x1, i10 = y1 * w + x0, i11 = y1 * w + x1;
          if (mask && (!mask[i00] || !mask[i01] || !mask[i10] || !mask[i11])) { valid = false; break; }
          const ax = px - x0, ay = py - y0;
          const w00 = (1 - ax) * (1 - ay), w01 = ax * (1 - ay), w10 = (1 - ax) * ay, w11 = ax * ay;
          const rp = p * 3;
          const c0 = w00 * buf[i00 * 3] + w01 * buf[i01 * 3] + w10 * buf[i10 * 3] + w11 * buf[i11 * 3] - refPatch[rp];
          const c1 = w00 * buf[i00 * 3 + 1] + w01 * buf[i01 * 3 + 1] + w10 * buf[i10 * 3 + 1] + w11 * buf[i11 * 3 + 1] - refPatch[rp + 1];
          const c2 = w00 * buf[i00 * 3 + 2] + w01 * buf[i01 * 3 + 2] + w10 * buf[i10 * 3 + 2] + w11 * buf[i11 * 3 + 2] - refPatch[rp + 2];
          sum += c0 * c0 + c1 * c1 + c2 * c2;
        }
        if (!valid) continue;
        viewCosts[nv++] = sum / (count * 3);
      }
    }
    // Require two independent support views. No optimistic single-view match.
    if (nv < 2) return Infinity;
    if (bestSupport > 0) {
      const m = Math.min(bestSupport, nv);
      let c = 0;
      for (let i = 0; i < m; i++) {
        let j = i;
        for (let r = i + 1; r < nv; r++) if (viewCosts[r] < viewCosts[j]) j = r;
        const sw = viewCosts[i]; viewCosts[i] = viewCosts[j]; viewCosts[j] = sw; c += viewCosts[i];
      }
      return c / m;
    }
    let c = 0;
    for (let i = 0; i < nv; i++) c += viewCosts[i];
    return c / nv;
  };

  for (let gy = 0; gy < ys.length; gy++) for (let gx = 0; gx < xs.length; gx++) {
    const x = xs[gx], y = ys[gy], id = gy * xs.length + gx;
    // Reference patch, rejected when any tap is masked (matches sample()).
    let ok = true, p = 0;
    for (let dy = -patch; dy <= patch && ok; dy++) for (let dx = -patch; dx <= patch; dx++, p++) {
      if (!bilinear(ref, refBuf, channels, x+dx, y+dy, tmp)) { ok = false; break; }
      for (let c = 0; c < channels; c++) refPatch[p*channels+c] = tmp[c];
      u0Arr[p] = (x + dx - ref.cx) / ref.fx;
      v0Arr[p] = (y + dy - ref.cy) / ref.fy;
    }
    if (!ok) continue;
    // Texture gate on RGB variance, identical for both costs.
    let m0 = 0, m1 = 0, m2 = 0;
    for (let dy = -patch; dy <= patch; dy++) for (let dx = -patch; dx <= patch; dx++) {
      bilinear(ref, refRgb, 3, x+dx, y+dy, tmp2); m0 += tmp2[0]; m1 += tmp2[1]; m2 += tmp2[2];
    }
    m0 /= count; m1 /= count; m2 /= count;
    let variance = 0;
    for (let dy = -patch; dy <= patch; dy++) for (let dx = -patch; dx <= patch; dx++) {
      bilinear(ref, refRgb, 3, x+dx, y+dy, tmp2); variance += (tmp2[0]-m0)**2 + (tmp2[1]-m1)**2 + (tmp2[2]-m2)**2;
    }
    variance /= count * 3;
    if (!(variance >= minVariance)) continue;
    let refMean = 0, refNorm = 0;
    if (zncc) {
      for (let i = 0; i < count; i++) refMean += refPatch[i];
      refMean /= count;
      for (let i = 0; i < count; i++) { const d = refPatch[i] - refMean; refCentered[i] = d; refNorm += d * d; }
      refNorm = Math.sqrt(refNorm);
      if (refNorm < 1e-6) continue;
    }
    // Precompute M_s * [u0, v0, 1] once per support view and patch tap for all depth hypotheses.
    for (let s = 0; s < numSup; s++) {
      const M = sup[s].M, base = s * count;
      for (let i = 0; i < count; i++) {
        const u0 = u0Arr[i], v0 = v0Arr[i];
        bx[base + i] = M[0] * u0 + M[1] * v0 + M[2];
        by[base + i] = M[3] * u0 + M[4] * v0 + M[5];
        bz[base + i] = M[6] * u0 + M[7] * v0 + M[8];
      }
    }
    hyp.fill(Infinity);
    let bestK = -1, best = Infinity;
    if (coarseStride <= 1) {
      for (let k = 0; k < planes; k++) {
        const c = evalPlane(k, refNorm);
        hyp[k] = c;
        if (c < best) { best = c; bestK = k; }
      }
    } else {
      // Two-stage coarse-to-fine search: evaluate every coarseStride-th plane, then refine around
      // the two lowest separated coarse minima so subpixel accuracy and uniqueness remain intact.
      let c1K = -1, c1 = Infinity, c2K = -1, c2 = Infinity;
      for (let k = 0; k < planes; k += coarseStride) {
        const c = evalPlane(k, refNorm);
        hyp[k] = c;
        if (c < c1) { c1 = c; c1K = k; }
      }
      if ((planes - 1) % coarseStride !== 0) {
        const k = planes - 1, c = evalPlane(k, refNorm);
        hyp[k] = c;
        if (c < c1) { c1 = c; c1K = k; }
      }
      if (c1K >= 0) {
        for (let k = 0; k < planes; k += coarseStride) {
          if (Math.abs(k - c1K) > coarseStride && hyp[k] < c2) { c2 = hyp[k]; c2K = k; }
        }
        const refine = (center) => {
          const lo = Math.max(0, center - coarseStride), hi = Math.min(planes - 1, center + coarseStride);
          for (let k = lo; k <= hi; k++) {
            const c = Number.isFinite(hyp[k]) ? hyp[k] : (hyp[k] = evalPlane(k, refNorm));
            if (c < best) { best = c; bestK = k; }
          }
        };
        refine(c1K);
        if (c2K >= 0) refine(c2K);
      }
    }
    if (bestK < 0) continue;
    cost[id] = best;
    // A minimum at a visibility/search boundary is censored evidence: the true
    // depth may lie outside the observed interval. Do not create a false surface.
    interior[id] = bestK > 0 && bestK < planes-1 && Number.isFinite(hyp[bestK-1]) && Number.isFinite(hyp[bestK+1]) ? 1 : 0;
    let second = Infinity;
    if (uniqueness < 1) for (let k = 0; k < planes; k++) if (Math.abs(k - bestK) > 2 && hyp[k] < second) second = hyp[k];
    unique[id] = uniqueness >= 1 || best <= uniqueness * second ? 1 : 0;
    let iz = invz[bestK];
    if (subpixel && interior[id]) {
      const cm = hyp[bestK-1], cp = hyp[bestK+1], den = cm - 2*best + cp;
      if (den > 0) iz += Math.max(-0.5, Math.min(0.5, 0.5*(cm - cp)/den)) * (invz[1] - invz[0]);
    }
    depth[id] = 1 / iz;
  }
  return { depth, cost, interior, unique };
}

/** Classical plane-sweep seed for the future adaptive surface optimizer.
 * Searches inverse depth. Never accepts held-out images or ground-truth geometry.
 * Patch cost assumes locally fronto-parallel, Lambertian surfaces and fixed exposure.
 */
export function reconstruct(views, options = {}) {
  validateViews(views);
  const train0 = views.filter(v => v.split === 'train'), ref0 = options.reference ? train0.find(v => v.id === options.reference) : train0[0];
  const { near = ref0?.depthRange?.near ?? 1, far = ref0?.depthRange?.far ?? 4, planes = 96, step = 4, patch = 1, maxCost = 0.001, minVariance = 0.00002, maxDepthJump = 0.12 } = options;
  if (!(Number.isFinite(near) && Number.isFinite(far) && near > 0 && far > near)) throw new Error('Require 0 < near < far');
  if (!Number.isInteger(planes) || planes < 3 || planes > 4096 || !Number.isInteger(step) || step < 1 || !Number.isInteger(patch) || patch < 1 || patch > 4) throw new Error('Invalid search resolution');
  if (![maxCost, minVariance, maxDepthJump].every(n => Number.isFinite(n) && n >= 0)) throw new Error('Invalid cost or discontinuity threshold');
  const train = views.filter(v => v.split === 'train');
  const ref = options.reference ? train.find(v => v.id === options.reference) : train[0];
  if (!ref) throw new Error('Reference must be a training view');
  const centre = unproject(ref, ref.cx, ref.cy, 0);
  const support = [], centres = [centre];
  for (const v of train) {
    const c = unproject(v, v.cx, v.cy, 0);
    if (centres.every(other => Math.hypot(...c.map((x, i) => x-other[i])) > 1e-6)) { support.push(v); centres.push(c); }
  }
  if (support.length < 2) throw new Error('Need two support cameras with translation from the reference');
  const xs = [], ys = [];
  for (let x = patch; x < ref.width - patch; x += step) xs.push(x);
  for (let y = patch; y < ref.height - patch; y += step) ys.push(y);
  if (xs.length < 2 || ys.length < 2) throw new Error('Grid must have at least two rows and columns');
  const depths = new Float32Array(xs.length * ys.length), costs = new Float32Array(depths.length).fill(Infinity);
  const positions = new Float32Array(depths.length * 3), uvs = new Float32Array(depths.length * 2);
  const sweep = sweepDepths(ref, support, xs, ys, { near, far, planes, patch, minVariance, cost: options.cost ?? 'ssd',
    bestSupport: options.bestSupport ? (options.bestK ?? 2) : 0, uniqueness: options.uniqueness ?? 1, subpixel: !!options.subpixel,
    coarseStride: options.coarseStride ?? 1 });
  let accepted = 0;
  for (let gy = 0; gy < ys.length; gy++) for (let gx = 0; gx < xs.length; gx++) {
    const x = xs[gx], y = ys[gy], id = gy * xs.length + gx;
    const bestZ = sweep.depth[id], bestCost = sweep.cost[id];
    const valid = sweep.interior[id] === 1 && bestZ > 0 && bestCost <= maxCost && sweep.unique[id] === 1;
    if (valid) { depths[id] = bestZ; accepted++; }
    costs[id] = bestCost;
    const p = unproject(ref, x, y, valid ? bestZ : near);
    // OpenCV world -> ARES world, a proper 180-degree X rotation.
    positions.set([p[0], -p[1], -p[2]], id*3);
    uvs.set([(x+0.5)/ref.width, (y+0.5)/ref.height], id*2);
  }
  const indices = [];
  function triangle(a, b, c) {
    const ds = [depths[a], depths[b], depths[c]];
    if (ds.every(z => z > 0) && Math.max(...ds)-Math.min(...ds) <= maxDepthJump*Math.min(...ds)) indices.push(a, b, c);
  }
  for (let y = 0; y < ys.length-1; y++) for (let x = 0; x < xs.length-1; x++) {
    const a = y*xs.length+x, b = a+1, c = a+xs.length, d = c+1;
    triangle(a, c, b); triangle(b, c, d);
  }
  if (!indices.length) throw new Error('No supported surface triangles: check calibration, texture, overlap and depth range');
  // Remove unsupported/unreferenced vertices so they cannot inflate the encoded AABB.
  const remap = new Map(), compactP = [], compactUv = [];
  const compactI = indices.map(i => {
    if (!remap.has(i)) { remap.set(i, remap.size); compactP.push(...positions.subarray(i*3, i*3+3)); compactUv.push(...uvs.subarray(i*2, i*2+2)); }
    return remap.get(i);
  });
  return { frame: { positions: Float32Array.from(compactP), uvs: Float32Array.from(compactUv), indices: Uint32Array.from(compactI) }, reference: ref, depths, costs, xs, ys,
    stats: { attempted: depths.length, accepted, vertices: compactP.length/3, triangles: compactI.length/3, trainingViews: train.map(v => v.id), supportViews: support.map(v => v.id) } };
}

/** Small CPU reference renderer for validation, NOT a browser performance benchmark.
 * Perspective-correct UVs, z-buffer, opaque unlit appearance. Near-plane-crossing
 * triangles are skipped; use cameras facing the entire patch for this experiment.
 */
export function renderSurface(frame, atlas, camera) {
  const { width, height } = camera;
  const rgb = new Uint8Array(width*height*3), depth = new Float32Array(width*height).fill(Infinity);
  const points = [];
  for (let i = 0; i < frame.positions.length; i += 3) points.push(project(camera, [frame.positions[i], -frame.positions[i+1], -frame.positions[i+2]]));
  const edge = (a,b,x,y) => (b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]);
  for (let t = 0; t < frame.indices.length; t += 3) {
    const ids = Array.from(frame.indices.subarray(t,t+3)), p = ids.map(i => points[i]);
    if (p.some(q => !q)) continue;
    const area = edge(p[0],p[1],p[2][0],p[2][1]);
    if (Math.abs(area) < 1e-9) continue;
    const x0 = Math.max(0,Math.ceil(Math.min(...p.map(q=>q[0])))), x1 = Math.min(width-1,Math.floor(Math.max(...p.map(q=>q[0]))));
    const y0 = Math.max(0,Math.ceil(Math.min(...p.map(q=>q[1])))), y1 = Math.min(height-1,Math.floor(Math.max(...p.map(q=>q[1]))));
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const b = [edge(p[1],p[2],x,y)/area,edge(p[2],p[0],x,y)/area,edge(p[0],p[1],x,y)/area];
      if (b.some(v=>v < -1e-7)) continue;
      const w = b.map((v,i)=>v/p[i][2]), iz = w.reduce((a,b)=>a+b,0), z = 1/iz, pixel = y*width+x;
      if (z >= depth[pixel]) continue;
      const uv = [0,1].map(c=>w.reduce((s,v,i)=>s+v*frame.uvs[ids[i]*2+c],0)/iz);
    const color = sample(atlas, Math.max(0,Math.min(atlas.width-1,uv[0]*atlas.width-0.5)), Math.max(0,Math.min(atlas.height-1,uv[1]*atlas.height-0.5)));
      if(!color)continue;
      depth[pixel] = z;
      for (let c = 0; c < 3; c++) rgb[pixel*3+c] = Math.round(color[c]*255);
    }
  }
  return { rgb, depth, width, height };
}

export function imageMetrics(render, target) {
  let squared = 0, fullSquared = 0, covered = 0, evaluated = 0;
  for (let i = 0; i < render.depth.length; i++) {
    if(target.mask&&!target.mask[i])continue;
    evaluated++;
    const hit = Number.isFinite(render.depth[i]);
    if (hit) covered++;
    for (let c = 0; c < 3; c++) {
      const e = ((render.rgb[i*3+c]-target.rgb[i*3+c])/255)**2;
      fullSquared += e;
      if (hit) squared += e;
    }
  }
  const psnr = mse => mse === 0 ? null : -10*Math.log10(mse);
  return { coverage: evaluated ? covered/evaluated : 0, coveredPixels: covered, evaluatedPixels:evaluated,
    coveredPsnrDb: covered ? psnr(squared/(covered*3)) : null,
    fullFrameBlackBackgroundPsnrDb: evaluated ? psnr(fullSquared/(evaluated*3)) : null, perfectMatchPsnrIsNull: true };
}
