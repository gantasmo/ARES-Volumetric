/**
 * Geometric depth refinement, 3D straight-line regularization, multi-frame parallax anchoring,
 * and object/person auto-masking for direct-to-ARES volumetric video.
 *
 * Key projective invariant exploited throughout:
 *   For ANY pinhole camera, a 3D straight line projects to a 2D line along which inverse depth
 *   q(s) = 1 / z(s) is STRICTLY LINEAR in 2D arc length s: q(s) = a * s + b.
 *   Similarly, any 3D plane satisfies q(u, v) = a * u + b * v + c.
 *
 * Therefore:
 *  - Guided edge filtering (`guidedDepthRefine`) runs in inverse-depth space (1/z) so flat walls
 *    and straight edges stay perspective-true while depth silhouettes snap cleanly to RGB edges.
 *  - Straight-line regularization (`enforceStraightLines`) detects high-contrast straight RGB edge
 *    segments and fits robust RANSAC linear 1/z(s) models using:
 *      (a) Quest 3 metric headset depth when captured from a headset ("headset-metric"), OR
 *      (b) multi-frame epipolar parallax anchors (`estimateParallaxDepth`) when the camera moves
 *          ("parallax-inferred"), OR
 *      (c) neural disparity along continuous pixel edges ("pixel-inferred").
 *  - Auto-masking (`autoForegroundMask` + `TemporalMaskStabilizer`) refines YOLO person/object
 *    masks to sharp RGB+depth boundaries, and automatically segments arbitrary foreground objects
 *    via depth-histogram + border flood-fill when no external detector mask is supplied.
 */
import { projectToCamera, unprojectFromCamera, type CalibratedCamera } from "./capture-calib.js";

/* ------------------------------------------------------------------------------------------------ */
/* RGB luminance & O(N) edge-aware box filtering                                                     */

function rgbToLuma(rgb: Uint8Array, W: number, H: number): Float32Array {
  const n = W * H;
  if (rgb.length < n * 3) throw new Error(`rgbToLuma: got ${rgb.length} bytes, need ${n * 3}`);
  const out = new Float32Array(n);
  for (let i = 0, o = 0; i < n; i++, o += 3) {
    out[i] = (0.299 * rgb[o]! + 0.587 * rgb[o + 1]! + 0.114 * rgb[o + 2]!) / 255;
  }
  return out;
}

/** O(N) separable sliding-window box sum over a W x H grid. */
function boxSum(src: Float32Array, W: number, H: number, r: number, out: Float32Array, tmp: Float32Array): void {
  // Horizontal pass
  for (let y = 0; y < H; y++) {
    const row = y * W;
    let acc = 0;
    const xInit = Math.min(W - 1, r);
    for (let x = 0; x <= xInit; x++) acc += src[row + x]!;
    for (let x = 0; x < W; x++) {
      tmp[row + x] = acc;
      const addX = x + r + 1;
      const subX = x - r;
      if (addX < W) acc += src[row + addX]!;
      if (subX >= 0) acc -= src[row + subX]!;
    }
  }
  // Vertical pass
  for (let x = 0; x < W; x++) {
    let acc = 0;
    const yInit = Math.min(H - 1, r);
    for (let y = 0; y <= yInit; y++) acc += tmp[y * W + x]!;
    for (let y = 0; y < H; y++) {
      out[y * W + x] = acc;
      const addY = y + r + 1;
      const subY = y - r;
      if (addY < H) acc += tmp[addY * W + x]!;
      if (subY >= 0) acc -= tmp[subY * W + x]!;
    }
  }
}

/* ------------------------------------------------------------------------------------------------ */
/* 1. Edge-preserving RGB-guided inverse-depth filter                                                */

export interface GuidedDepthOptions {
  /** Filter window radius in pixels. Default 4. */
  radius?: number;
  /** Guidance regularization epsilon (smaller = tighter snap to RGB edges). Default 0.0025. */
  eps?: number;
  /** Maximum allowed relative depth adjustment (guards against bleeding across faint silhouettes). Default 0.14. */
  maxRelShift?: number;
  near?: number;
  far?: number;
}

/**
 * Refine a metric depth map (metres, 0 = invalid) in inverse-depth space (1/z) using an O(N)
 * RGB-guided filter (He et al.). Snaps soft depth silhouettes onto exact RGB edges and removes
 * sensor jitter while keeping perspective lines and planes undistorted.
 */
export function guidedDepthRefine(
  depth: Float32Array,
  rgb: Uint8Array,
  W: number,
  H: number,
  mask?: Uint8Array | null,
  opts: GuidedDepthOptions = {},
): Float32Array {
  const n = W * H;
  const r = Math.max(1, opts.radius ?? 4);
  const eps = opts.eps ?? 0.0025;
  const maxRelShift = opts.maxRelShift ?? 0.14;
  const near = opts.near ?? 0.2;
  const far = opts.far ?? 8.0;

  const I = rgbToLuma(rgb, W, H);
  const wValid = new Float32Array(n);
  const wI = new Float32Array(n);
  const wP = new Float32Array(n);
  const wII = new Float32Array(n);
  const wIP = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    const z = depth[i]!;
    if (!(z > 0) || (mask && mask[i]! < 128)) continue;
    const q = 1 / z;
    const g = I[i]!;
    wValid[i] = 1;
    wI[i] = g;
    wP[i] = q;
    wII[i] = g * g;
    wIP[i] = g * q;
  }

  const tmp = new Float32Array(n);
  const sumW = new Float32Array(n);
  const sumI = new Float32Array(n);
  const sumP = new Float32Array(n);
  const sumII = new Float32Array(n);
  const sumIP = new Float32Array(n);

  boxSum(wValid, W, H, r, sumW, tmp);
  boxSum(wI, W, H, r, sumI, tmp);
  boxSum(wP, W, H, r, sumP, tmp);
  boxSum(wII, W, H, r, sumII, tmp);
  boxSum(wIP, W, H, r, sumIP, tmp);

  const a = new Float32Array(n);
  const b = new Float32Array(n);
  const coefW = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const sw = sumW[i]!;
    if (sw < 3) continue;
    const invW = 1 / sw;
    const mI = sumI[i]! * invW;
    const mP = sumP[i]! * invW;
    const varI = Math.max(0, sumII[i]! * invW - mI * mI);
    const covIP = sumIP[i]! * invW - mI * mP;
    const ai = covIP / (varI + eps);
    a[i] = ai;
    b[i] = mP - ai * mI;
    coefW[i] = 1;
  }

  const sumA = new Float32Array(n);
  const sumB = new Float32Array(n);
  const sumCW = new Float32Array(n);
  boxSum(a, W, H, r, sumA, tmp);
  boxSum(b, W, H, r, sumB, tmp);
  boxSum(coefW, W, H, r, sumCW, tmp);

  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const z0 = depth[i]!;
    if (!(z0 > 0) || (mask && mask[i]! < 128)) continue;
    const cw = sumCW[i]!;
    if (cw < 1) { out[i] = z0; continue; }
    const qNew = (sumA[i]! * I[i]! + sumB[i]!) / cw;
    if (!(qNew > 1e-4)) { out[i] = z0; continue; }
    let zNew = 1 / qNew;
    // Clamp shift so guided smoothing never pulls across faint foreground/background transitions.
    const lo = Math.max(near, z0 * (1 - maxRelShift));
    const hi = Math.min(far, z0 * (1 + maxRelShift));
    if (zNew < lo) zNew = lo;
    else if (zNew > hi) zNew = hi;
    out[i] = zNew;
  }
  return out;
}

/* ------------------------------------------------------------------------------------------------ */
/* 2. Fast 2D straight line segment detector (gradient-orientation region growing)                   */

export interface LineSegment2D {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  length: number;
  /** Average gradient magnitude along the segment. */
  strength: number;
  /** Unit normal pointing perpendicular to the segment in image coordinates. */
  nx: number;
  ny: number;
  /** Pixel indices (y * W + x) belonging to this straight segment. */
  pixels: Int32Array;
}

export interface DetectLinesOptions {
  /** Minimum Sobel gradient magnitude (0..1 scale). Default 0.08. */
  gradThreshold?: number;
  /** Maximum gradient angle deviation within a grown straight edge (radians). Default 0.22 (~12.6 deg). */
  angleTol?: number;
  /** Minimum segment length in pixels. Default max(12, round(W * 0.04)). */
  minLength?: number;
  /** Maximum perpendicular RMS deviation from ideal 2D line (pixels). Default 1.25. */
  maxRmsPx?: number;
  /** Maximum number of strongest segments returned. Default 128. */
  maxSegments?: number;
}

/** Detect crisp 2D straight line segments (architectural edges, tables, doorframes, screens) in RGB24. */
export function detectStraightSegments(
  rgb: Uint8Array,
  W: number,
  H: number,
  opts: DetectLinesOptions = {},
): LineSegment2D[] {
  const n = W * H;
  const gradThr = opts.gradThreshold ?? 0.08;
  const angleTol = opts.angleTol ?? 0.22;
  const minLength = opts.minLength ?? Math.max(12, Math.round(W * 0.04));
  const maxRmsPx = opts.maxRmsPx ?? 1.25;
  const maxSegments = opts.maxSegments ?? 128;

  const luma = rgbToLuma(rgb, W, H);
  const mag = new Float32Array(n);
  const ang = new Float32Array(n);
  const gxBuf = new Float32Array(n);
  const gyBuf = new Float32Array(n);

  // Sobel gradients
  for (let y = 1; y < H - 1; y++) {
    const r0 = (y - 1) * W, r1 = y * W, r2 = (y + 1) * W;
    for (let x = 1; x < W - 1; x++) {
      const gx =
        -luma[r0 + x - 1]! + luma[r0 + x + 1]! -
        2 * luma[r1 + x - 1]! + 2 * luma[r1 + x + 1]! -
        luma[r2 + x - 1]! + luma[r2 + x + 1]!;
      const gy =
        -luma[r0 + x - 1]! - 2 * luma[r0 + x]! - luma[r0 + x + 1]! +
        luma[r2 + x - 1]! + 2 * luma[r2 + x]! + luma[r2 + x + 1]!;
      const m = Math.hypot(gx, gy) * 0.25;
      const i = r1 + x;
      gxBuf[i] = gx;
      gyBuf[i] = gy;
      mag[i] = m;
      if (m >= gradThr) ang[i] = Math.atan2(gy, gx);
    }
  }

  // 1-pixel non-maximum suppression along gradient direction
  const edgeMask = new Uint8Array(n);
  const seeds: number[] = [];
  for (let y = 1; y < H - 1; y++) {
    const row = y * W;
    for (let x = 1; x < W - 1; x++) {
      const i = row + x;
      const m = mag[i]!;
      if (m < gradThr) continue;
      const a = ((ang[i]! * 180) / Math.PI + 180) % 180;
      let m1 = 0, m2 = 0;
      if (a < 22.5 || a >= 157.5) { m1 = mag[i - 1]!; m2 = mag[i + 1]!; }
      else if (a < 67.5) { m1 = mag[i - W - 1]!; m2 = mag[i + W + 1]!; }
      else if (a < 112.5) { m1 = mag[i - W]!; m2 = mag[i + W]!; }
      else { m1 = mag[i - W + 1]!; m2 = mag[i + W - 1]!; }
      if (m >= m1 && m >= m2) {
        edgeMask[i] = 1;
        seeds.push(i);
      }
    }
  }

  // Process strongest edge pixels first
  seeds.sort((a, b) => mag[b]! - mag[a]!);
  const visited = new Uint8Array(n);
  const queue = new Int32Array(Math.min(n, 16384));
  const segments: LineSegment2D[] = [];
  const cosTol = Math.cos(angleTol);

  for (let si = 0; si < seeds.length; si++) {
    const start = seeds[si]!;
    if (visited[start]) continue;
    visited[start] = 1;

    let qh = 0, qt = 0;
    queue[qt++] = start;
    let sumCos = Math.cos(ang[start]!);
    let sumSin = Math.sin(ang[start]!);
    let count = 1;
    const chain: number[] = [start];

    while (qh < qt && chain.length < 4096) {
      const cur = queue[qh++]!;
      const cy = Math.floor(cur / W), cx = cur - cy * W;
      const meanLen = Math.hypot(sumCos, sumSin) || 1;
      const mc = sumCos / meanLen, ms = sumSin / meanLen;

      for (let dy = -1; dy <= 1; dy++) {
        const ny = cy + dy;
        if (ny < 1 || ny >= H - 1) continue;
        const nrow = ny * W;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = cx + dx;
          if (nx < 1 || nx >= W - 1) continue;
          const ni = nrow + nx;
          if (!edgeMask[ni] || visited[ni]) continue;
          const ac = Math.cos(ang[ni]!), as = Math.sin(ang[ni]!);
          if (ac * mc + as * ms >= cosTol) {
            visited[ni] = 1;
            sumCos += ac;
            sumSin += as;
            count++;
            chain.push(ni);
            if (qt < queue.length) queue[qt++] = ni;
          }
        }
      }
    }

    if (count < minLength) continue;

    // 2D weighted PCA fit to validate genuine straightness
    let sw = 0, mx = 0, my = 0;
    for (let k = 0; k < chain.length; k++) {
      const idx = chain[k]!;
      const w = mag[idx]!;
      const y = Math.floor(idx / W), x = idx - y * W;
      sw += w; mx += w * x; my += w * y;
    }
    mx /= sw; my /= sw;
    let sxx = 0, sxy = 0, syy = 0;
    for (let k = 0; k < chain.length; k++) {
      const idx = chain[k]!;
      const w = mag[idx]!;
      const y = Math.floor(idx / W), x = idx - y * W;
      const dx = x - mx, dy = y - my;
      sxx += w * dx * dx; sxy += w * dx * dy; syy += w * dy * dy;
    }
    const theta = 0.5 * Math.atan2(2 * sxy, sxx - syy);
    const dirX = Math.cos(theta), dirY = Math.sin(theta);
    const normX = -dirY, normY = dirX;

    let tMin = Infinity, tMax = -Infinity, perpSq = 0;
    for (let k = 0; k < chain.length; k++) {
      const idx = chain[k]!;
      const y = Math.floor(idx / W), x = idx - y * W;
      const dx = x - mx, dy = y - my;
      const t = dx * dirX + dy * dirY;
      const p = dx * normX + dy * normY;
      if (t < tMin) tMin = t;
      if (t > tMax) tMax = t;
      perpSq += p * p;
    }
    const len = tMax - tMin;
    const rms = Math.sqrt(perpSq / chain.length);
    if (len < minLength || rms > maxRmsPx) continue;

    segments.push({
      x0: mx + tMin * dirX,
      y0: my + tMin * dirY,
      x1: mx + tMax * dirX,
      y1: my + tMax * dirY,
      length: len,
      strength: sw / chain.length,
      nx: normX,
      ny: normY,
      pixels: Int32Array.from(chain),
    });
  }

  segments.sort((a, b) => b.length * b.strength - a.length * a.strength);
  return segments.slice(0, maxSegments);
}

/* ------------------------------------------------------------------------------------------------ */
/* 3. 3D Straight-Line Regularizer (headset metric depth OR pixel/parallax-inferred)                 */

export interface StraightLineOptions {
  /**
   * Optional authoritative metric depth map from the headset (Quest 3 environment depth) OR
   * triangulated multi-frame parallax anchors. When supplied, 3D lines are fitted to this guide
   * first ("headset-metric" / "parallax-inferred"), falling back to continuous depth pixels
   * ("pixel-inferred") where the guide is sparse.
   */
  metricGuide?: Float32Array | null;
  /** Label describing `metricGuide` provenance. Default "headset-metric". */
  guideSource?: "headset-metric" | "parallax-inferred";
  /** Relative depth jump that splits a 2D line across an occlusion boundary. Default 0.08. */
  splitJump?: number;
  /** Blend factor toward the fitted 3D straight line (0..1). Default 0.85. */
  blend?: number;
  /** Perpendicular strip half-width in pixels around each line to regularize. Default 2. */
  stripRadius?: number;
  /** RGB color tolerance (0..1 per channel RMS) preventing cross-edge bleed on the strip. Default 0.12. */
  colorTol?: number;
  near?: number;
  far?: number;
}

export interface StraightLineResult {
  depth: Float32Array;
  segmentsDetected: number;
  segmentsEnforced: number;
  pixelsRefined: number;
  mode: "headset-metric" | "parallax-inferred" | "pixel-inferred";
}

/** Deterministic RANSAC + OLS refit of inverse depth `q = a * s + b` along a continuous 1D run. */
function fitLinearInverseDepth(
  sArr: number[],
  qArr: number[],
  tolQ: number,
): { a: number; b: number; inliers: number; medRes: number } | null {
  const m = sArr.length;
  if (m < 6) return null;
  let bestCount = 0;
  let bestA = 0, bestB = 0;
  // Deterministic evenly spaced pair proposals (fast, reproducible, zero RNG variance)
  const stride = Math.max(1, Math.floor(m / 12));
  for (let i = 0; i < m - 2; i += stride) {
    for (let j = i + Math.max(2, stride); j < m; j += stride) {
      const ds = sArr[j]! - sArr[i]!;
      if (Math.abs(ds) < 2) continue;
      const a = (qArr[j]! - qArr[i]!) / ds;
      const b = qArr[i]! - a * sArr[i]!;
      let cnt = 0;
      for (let k = 0; k < m; k++) {
        if (Math.abs(qArr[k]! - (a * sArr[k]! + b)) <= tolQ) cnt++;
      }
      if (cnt > bestCount) { bestCount = cnt; bestA = a; bestB = b; }
    }
  }
  if (bestCount < Math.max(6, Math.ceil(m * 0.55))) return null;

  // OLS refit on inliers
  let sw = 0, ms = 0, mq = 0;
  for (let k = 0; k < m; k++) {
    if (Math.abs(qArr[k]! - (bestA * sArr[k]! + bestB)) > tolQ) continue;
    sw++; ms += sArr[k]!; mq += qArr[k]!;
  }
  if (sw < 6) return null;
  ms /= sw; mq /= sw;
  let sss = 0, ssq = 0;
  for (let k = 0; k < m; k++) {
    if (Math.abs(qArr[k]! - (bestA * sArr[k]! + bestB)) > tolQ) continue;
    const ds = sArr[k]! - ms;
    sss += ds * ds;
    ssq += ds * (qArr[k]! - mq);
  }
  const a = sss > 1e-8 ? ssq / sss : 0;
  const b = mq - a * ms;
  const res: number[] = [];
  for (let k = 0; k < m; k++) {
    const r = Math.abs(qArr[k]! - (a * sArr[k]! + b));
    if (r <= tolQ * 1.5) res.push(r);
  }
  if (res.length < Math.max(6, Math.ceil(m * 0.55))) return null;
  res.sort((x, y) => x - y);
  return { a, b, inliers: res.length, medRes: res[res.length >> 1]! };
}

/**
 * Enforce exact projective 3D collinearity (`1/z(s) = a*s + b`) along detected straight RGB edges.
 * Uses headset metric depth (`metricGuide`) when available, or multi-frame parallax / pixel depth.
 */
export function enforceStraightLines(
  depth: Float32Array,
  rgb: Uint8Array,
  W: number,
  H: number,
  segments: LineSegment2D[],
  opts: StraightLineOptions = {},
): StraightLineResult {
  const out = depth.slice();
  const guide = opts.metricGuide ?? null;
  const splitJump = opts.splitJump ?? 0.08;
  const blend = Math.max(0, Math.min(1, opts.blend ?? 0.85));
  const stripR = Math.max(0, Math.min(4, opts.stripRadius ?? 2));
  const colorTolSq = (opts.colorTol ?? 0.12) ** 2 * 3 * 255 * 255;
  const near = opts.near ?? 0.2;
  const far = opts.far ?? 10.0;

  let enforced = 0;
  let pixelsRefined = 0;
  let usedGuide = false;

  for (const seg of segments) {
    const steps = Math.max(2, Math.ceil(seg.length));
    const dx = (seg.x1 - seg.x0) / steps;
    const dy = (seg.y1 - seg.y0) / steps;

    // Sample along BOTH sides (+1.5 px and -1.5 px along edge normal) so foreground occlusion
    // boundaries fit their true side cleanly instead of mixing foreground and background pixels.
    for (const side of [-1, 1]) {
      const ox = seg.nx * side * 1.25;
      const oy = seg.ny * side * 1.25;

      // Split sampled points into depth-continuous runs
      const runs: { s: number[]; q: number[]; xs: number[]; ys: number[]; fromGuide: boolean }[] = [];
      let curS: number[] = [], curQ: number[] = [], curX: number[] = [], curY: number[] = [];
      let curGuideHits = 0;
      let prevZ = 0;

      const flushRun = () => {
        if (curS.length >= 6) {
          runs.push({ s: curS, q: curQ, xs: curX, ys: curY, fromGuide: curGuideHits >= 6 });
        }
        curS = []; curQ = []; curX = []; curY = []; curGuideHits = 0; prevZ = 0;
      };

      for (let t = 0; t <= steps; t++) {
        const px = Math.round(seg.x0 + dx * t + ox);
        const py = Math.round(seg.y0 + dy * t + oy);
        if (px < 0 || px >= W || py < 0 || py >= H) { flushRun(); continue; }
        const idx = py * W + px;
        const gz = guide ? guide[idx]! : 0;
        const dz = depth[idx]!;
        const z = gz >= near && gz <= far ? gz : (dz >= near && dz <= far ? dz : 0);
        if (!(z > 0)) { flushRun(); continue; }
        if (prevZ > 0 && Math.abs(z - prevZ) / (z < prevZ ? z : prevZ) > splitJump) {
          flushRun();
        }
        curS.push(t);
        curQ.push(1 / z);
        curX.push(px);
        curY.push(py);
        if (gz >= near && gz <= far) curGuideHits++;
        prevZ = z;
      }
      flushRun();

      for (const run of runs) {
        // Compute a scale-appropriate inverse-depth tolerance (~3.5% relative depth)
        const qMed = run.q[run.q.length >> 1]!;
        const tolQ = Math.max(0.008, qMed * 0.035);
        const fit = fitLinearInverseDepth(run.s, run.q, tolQ);
        if (!fit) continue;
        enforced++;
        if (run.fromGuide) usedGuide = true;

        for (let k = 0; k < run.s.length; k++) {
          const s = run.s[k]!;
          const qFit = fit.a * s + fit.b;
          if (!(qFit > 1e-4)) continue;
          const zFit = Math.max(near, Math.min(far, 1 / qFit));
          const bx = run.xs[k]!, by = run.ys[k]!;
          const bIdx = by * W + bx;
          const br = rgb[bIdx * 3]!, bg = rgb[bIdx * 3 + 1]!, bb = rgb[bIdx * 3 + 2]!;

          // Apply smoothly across the same-side color-consistent strip
          for (let d = 0; d <= stripR; d++) {
            const sx = Math.round(bx + seg.nx * side * d);
            const sy = Math.round(by + seg.ny * side * d);
            if (sx < 0 || sx >= W || sy < 0 || sy >= H) continue;
            const si = sy * W + sx;
            const zCur = out[si]!;
            if (!(zCur > 0)) continue;
            // Never pull across a silhouette or RGB color discontinuity
            if (Math.abs(zCur - zFit) / (zCur < zFit ? zCur : zFit) > splitJump * 2) continue;
            const dr = rgb[si * 3]! - br, dg = rgb[si * 3 + 1]! - bg, db = rgb[si * 3 + 2]! - bb;
            if (dr * dr + dg * dg + db * db > colorTolSq) continue;
            const w = blend * (1 - d / (stripR + 1.5));
            const qBlended = (1 - w) * (1 / zCur) + w * (1 / zFit);
            if (qBlended > 1e-4) {
              out[si] = 1 / qBlended;
              pixelsRefined++;
            }
          }
        }
      }
    }
  }

  const mode = usedGuide
    ? (opts.guideSource ?? "headset-metric")
    : "pixel-inferred";
  return { depth: out, segmentsDetected: segments.length, segmentsEnforced: enforced, pixelsRefined, mode };
}

/* ------------------------------------------------------------------------------------------------ */
/* 4. Multi-Frame Epipolar Parallax Depth Anchors                                                    */

export interface ParallaxOptions {
  near?: number;
  far?: number;
  /** Number of inverse-depth hypotheses along each epipolar line. Default 32. */
  planes?: number;
  /** Minimum camera translation baseline in metres to attempt parallax triangulation. Default 0.015. */
  minBaselineMeters?: number;
  /** Minimum ZNCC correlation score [0..1] to accept a parallax match. Default 0.78. */
  minNcc?: number;
  /** Minimum score gap between best and second-best non-adjacent depth plane. Default 0.04. */
  minMargin?: number;
  /** Pixel stride when sampling candidate edge/corner pixels. Default 4. */
  stride?: number;
}

export interface ParallaxResult {
  /** Sparse metric depth anchors (W x H, metres, 0 = unmatched). */
  anchors: Float32Array;
  anchorCount: number;
  baselineMeters: number;
}

/**
 * Triangulate sparse metric depth anchors on high-gradient pixels/edges from two consecutive
 * calibrated frames via epipolar ZNCC search. Feeds straight into `fuseHybridDepth` and
 * `enforceStraightLines` so straight lines and depth scale lock onto real geometric parallax
 * even without a headset depth sensor.
 */
export function estimateParallaxDepth(
  prevRgb: Uint8Array,
  currRgb: Uint8Array,
  prevCam: CalibratedCamera,
  currCam: CalibratedCamera,
  W: number,
  H: number,
  opts: ParallaxOptions = {},
): ParallaxResult | null {
  const baseline = Math.hypot(
    currCam.pose.position[0] - prevCam.pose.position[0],
    currCam.pose.position[1] - prevCam.pose.position[1],
    currCam.pose.position[2] - prevCam.pose.position[2],
  );
  if (baseline < (opts.minBaselineMeters ?? 0.015)) return null;

  const near = opts.near ?? 0.3;
  const far = opts.far ?? 5.0;
  const planes = Math.max(8, opts.planes ?? 32);
  const minNcc = opts.minNcc ?? 0.78;
  const minMargin = opts.minMargin ?? 0.04;
  const stride = Math.max(2, opts.stride ?? 4);

  const lPrev = rgbToLuma(prevRgb, W, H);
  const lCurr = rgbToLuma(currRgb, W, H);
  const anchors = new Float32Array(W * H);
  let anchorCount = 0;

  // Scale cameras cleanly to W x H if intrinsics differ from image buffer resolution
  const scaleCam = (cam: CalibratedCamera): CalibratedCamera => {
    const sx = W / cam.intrinsics.width, sy = H / cam.intrinsics.height;
    return {
      id: cam.id,
      pose: cam.pose,
      intrinsics: {
        width: W, height: H,
        fx: cam.intrinsics.fx * sx, fy: cam.intrinsics.fy * sy,
        cx: cam.intrinsics.cx * sx, cy: cam.intrinsics.cy * sy,
      },
    };
  };
  const cPrev = scaleCam(prevCam);
  const cCurr = scaleCam(currCam);

  const invNear = 1 / near, invFar = 1 / far;
  const patchCurr = new Float32Array(25);
  const scores = new Float32Array(planes);

  const sampleBilinear = (img: Float32Array, u: number, v: number): number => {
    const x0 = Math.floor(u), y0 = Math.floor(v);
    if (x0 < 0 || x0 >= W - 1 || y0 < 0 || y0 >= H - 1) return -1;
    const fx = u - x0, fy = v - y0;
    const i00 = y0 * W + x0;
    return (
      (img[i00]! * (1 - fx) + img[i00 + 1]! * fx) * (1 - fy) +
      (img[i00 + W]! * (1 - fx) + img[i00 + W + 1]! * fx) * fy
    );
  };

  for (let y = 3; y < H - 3; y += stride) {
    for (let x = 3; x < W - 3; x += stride) {
      // Only triangulate textured edge/corner pixels (flat regions have ambiguous parallax)
      const i = y * W + x;
      const gx = lCurr[i + 1]! - lCurr[i - 1]!;
      const gy = lCurr[i + W]! - lCurr[i - W]!;
      if (gx * gx + gy * gy < 0.0025) continue;

      // Extract centered 5x5 patch in current frame
      let meanC = 0;
      let k = 0;
      for (let dy = -2; dy <= 2; dy++) {
        const row = (y + dy) * W;
        for (let dx = -2; dx <= 2; dx++) {
          const v = lCurr[row + x + dx]!;
          patchCurr[k++] = v;
          meanC += v;
        }
      }
      meanC /= 25;
      let varC = 0;
      for (let p = 0; p < 25; p++) {
        const d = patchCurr[p]! - meanC;
        patchCurr[p] = d;
        varC += d * d;
      }
      if (varC < 0.004) continue;
      const invNormC = 1 / Math.sqrt(varC);

      let bestIdx = -1, bestScore = -1;
      for (let pl = 0; pl < planes; pl++) {
        const frac = pl / (planes - 1);
        const z = 1 / (invFar + frac * (invNear - invFar));
        const pW = unprojectFromCamera(cCurr, x + 0.5, y + 0.5, z);
        const uv = projectToCamera(cPrev, pW);
        if (!uv || uv[0] < 3 || uv[0] >= W - 3 || uv[1] < 3 || uv[1] >= H - 3) {
          scores[pl] = -1;
          continue;
        }
        const pu = uv[0] - 0.5, pv = uv[1] - 0.5;
        // Require at least 0.75 px parallax displacement so depth is observable
        if (Math.hypot(pu - x, pv - y) < 0.75) { scores[pl] = -1; continue; }

        let meanP = 0;
        let ok = true;
        const vals = new Float32Array(25);
        let q = 0;
        for (let dy = -2; dy <= 2; dy++) {
          for (let dx = -2; dx <= 2; dx++) {
            const s = sampleBilinear(lPrev, pu + dx, pv + dy);
            if (s < 0) { ok = false; break; }
            vals[q++] = s;
            meanP += s;
          }
          if (!ok) break;
        }
        if (!ok) { scores[pl] = -1; continue; }
        meanP /= 25;
        let varP = 0, dotCP = 0;
        for (let p = 0; p < 25; p++) {
          const dp = vals[p]! - meanP;
          varP += dp * dp;
          dotCP += patchCurr[p]! * dp;
        }
        const ncc = varP > 1e-6 ? dotCP * invNormC / Math.sqrt(varP) : -1;
        scores[pl] = ncc;
        if (ncc > bestScore) { bestScore = ncc; bestIdx = pl; }
      }

      if (bestIdx < 0 || bestScore < minNcc) continue;
      // Uniqueness check against non-adjacent planes
      let secondBest = -1;
      for (let pl = 0; pl < planes; pl++) {
        if (Math.abs(pl - bestIdx) <= 2) continue;
        if (scores[pl]! > secondBest) secondBest = scores[pl]!;
      }
      if (bestScore - secondBest < minMargin) continue;

      // Sub-plane parabolic interpolation for higher depth precision
      let bestPos = bestIdx;
      if (bestIdx > 0 && bestIdx < planes - 1) {
        const sL = scores[bestIdx - 1]!, sC = scores[bestIdx]!, sR = scores[bestIdx + 1]!;
        const denom = 2 * (sL - 2 * sC + sR);
        if (Math.abs(denom) > 1e-6) {
          const delta = Math.max(-0.5, Math.min(0.5, (sL - sR) / denom));
          bestPos = bestIdx + delta;
        }
      }
      const invZ = invFar + (bestPos / (planes - 1)) * (invNear - invFar);
      const zEst = 1 / invZ;
      // Splat 3x3 anchor so line regularizer & tile field get reliable hits
      for (let dy = -1; dy <= 1; dy++) {
        const row = (y + dy) * W;
        for (let dx = -1; dx <= 1; dx++) {
          if (anchors[row + x + dx] === 0) anchors[row + x + dx] = zEst;
        }
      }
      anchorCount++;
    }
  }

  return anchorCount > 0 ? { anchors, anchorCount, baselineMeters: baseline } : null;
}

/* ------------------------------------------------------------------------------------------------ */
/* 5. Object & Person Auto-Masking + RGB/Depth Edge Refinement + Temporal Hysteresis                 */

export interface AutoMaskOptions {
  /**
   * "auto": refine external YOLO person/object mask when present, OR automatically segment the
   * foreground object/person from depth + center salience when no external mask is provided.
   * "refine-only": only refine an external mask (returns null if none given).
   * "salient-depth": always run depth-salience foreground extraction (ignoring external mask).
   * "off": disable masking (returns null).
   */
  mode?: "auto" | "refine-only" | "salient-depth" | "off";
  /** Relative depth jump separating foreground object from background wall. Default 0.14. */
  bgDepthGap?: number;
  /** Guided mask refinement radius in pixels. Default 3. */
  refineRadius?: number;
}

/** 3x3 morphological close (dilate then erode) to fill tiny internal holes in foreground masks. */
function morphClose(mask: Uint8Array, W: number, H: number): Uint8Array {
  const n = W * H;
  const dil = new Uint8Array(n);
  for (let y = 0; y < H; y++) {
    const y0 = Math.max(0, y - 1), y1 = Math.min(H - 1, y + 1);
    for (let x = 0; x < W; x++) {
      const x0 = Math.max(0, x - 1), x1 = Math.min(W - 1, x + 1);
      let hit = 0;
      for (let yy = y0; yy <= y1 && !hit; yy++) {
        const row = yy * W;
        for (let xx = x0; xx <= x1; xx++) if (mask[row + xx]! >= 128) { hit = 1; break; }
      }
      dil[y * W + x] = hit ? 255 : 0;
    }
  }
  const out = new Uint8Array(n);
  for (let y = 0; y < H; y++) {
    const y0 = Math.max(0, y - 1), y1 = Math.min(H - 1, y + 1);
    for (let x = 0; x < W; x++) {
      const x0 = Math.max(0, x - 1), x1 = Math.min(W - 1, x + 1);
      let all = 1;
      for (let yy = y0; yy <= y1 && all; yy++) {
        const row = yy * W;
        for (let xx = x0; xx <= x1; xx++) if (dil[row + xx]! < 128) { all = 0; break; }
      }
      out[y * W + x] = all ? 255 : 0;
    }
  }
  return out;
}

/**
 * Refine a coarse binary mask (e.g. 320x320 YOLO person/object mask) to sharp RGB + depth
 * boundaries: snaps edges via guided luma filtering and trims flying-pixel background fringes
 * whose depth sits well behind the foreground median depth.
 */
function refineMaskWithRgbDepth(
  rawMask: Uint8Array,
  rgb: Uint8Array,
  depth: Float32Array,
  W: number,
  H: number,
  radius: number,
  bgGap: number,
): Uint8Array {
  const n = W * H;
  const closed = morphClose(rawMask, W, H);
  // Estimate true foreground depth ceiling inside the coarse mask:
  // If the coarse mask spills onto a distant background wall, a 1D Otsu split in inverse depth
  // inside the mask cleanly isolates the near subject/object from the spilled background fringe.
  const fgDepths: number[] = [];
  for (let i = 0; i < n; i++) {
    if (closed[i]! >= 128 && depth[i]! > 0) fgDepths.push(depth[i]!);
  }
  let maxFgZ = Infinity;
  if (fgDepths.length >= 16) {
    let qLo = Infinity, qHi = -Infinity;
    for (let i = 0; i < fgDepths.length; i++) {
      const q = 1 / fgDepths[i]!;
      if (q < qLo) qLo = q;
      if (q > qHi) qHi = q;
    }
    const B = 32;
    let splitZ = Infinity;
    if (qHi - qLo > 1e-4) {
      const h = new Float64Array(B);
      const scale = (B - 1) / (qHi - qLo);
      for (let i = 0; i < fgDepths.length; i++) {
        const bi = Math.min(B - 1, Math.max(0, Math.floor((1 / fgDepths[i]! - qLo) * scale)));
        h[bi]!++;
      }
      let tot = 0;
      for (let b = 0; b < B; b++) tot += b * h[b]!;
      let w0 = 0, s0 = 0, bestVar = -1, bestB = B >> 1;
      for (let b = 0; b < B - 1; b++) {
        w0 += h[b]!;
        if (w0 === 0) continue;
        const w1 = fgDepths.length - w0;
        if (w1 === 0) break;
        s0 += b * h[b]!;
        const m0 = s0 / w0, m1 = (tot - s0) / w1;
        const v = w0 * w1 * (m0 - m1) * (m0 - m1);
        if (v > bestVar) { bestVar = v; bestB = b; }
      }
      // Compute mean depth of far cluster (<= bestB) vs near cluster (> bestB)
      let nearSum = 0, nearN = 0, farSum = 0, farN = 0;
      const qSplit = qLo + (bestB + 0.5) / scale;
      for (let i = 0; i < fgDepths.length; i++) {
        const z = fgDepths[i]!;
        if (1 / z >= qSplit) { nearSum += z; nearN++; } else { farSum += z; farN++; }
      }
      if (nearN >= 8 && farN >= 8) {
        const zNearMean = nearSum / nearN;
        const zFarMean = farSum / farN;
        // Require a genuine background wall jump (> 1.63x deeper) so a person's head/arms/shoulders
        // are NEVER misclassified as background fringe.
        if (zFarMean > zNearMean * (1 + bgGap * 4.5)) {
          splitZ = 1 / qSplit;
        }
      }
    }
    fgDepths.sort((a, b) => a - b);
    const p95 = fgDepths[Math.min(fgDepths.length - 1, Math.floor(fgDepths.length * 0.95))]!;
    maxFgZ = Math.min(splitZ, p95 * (1 + bgGap * 2));
  }

  // Peel ONLY exterior-connected background fringe beyond maxFgZ (never cut interior body parts).
  const peeled = new Uint8Array(n);
  if (maxFgZ < Infinity) {
    const q = new Int32Array(n);
    let qh = 0, qt = 0;
    for (let y = 0; y < H; y++) {
      const row = y * W;
      for (let x = 0; x < W; x++) {
        const i = row + x;
        if (closed[i]! < 128) continue;
        const z = depth[i]!;
        if (!(z > maxFgZ)) continue;
        // Seed only pixels touching the mask exterior
        const touchesBg =
          x === 0 || x === W - 1 || y === 0 || y === H - 1 ||
          closed[i - 1]! < 128 || closed[i + 1]! < 128 ||
          closed[i - W]! < 128 || closed[i + W]! < 128;
        if (touchesBg) { peeled[i] = 1; q[qt++] = i; }
      }
    }
    while (qh < qt) {
      const i = q[qh++]!;
      const y = Math.floor(i / W), x = i - y * W;
      const tryN = (ni: number) => {
        if (peeled[ni] || closed[ni]! < 128) return;
        const z = depth[ni]!;
        if (z > maxFgZ) { peeled[ni] = 1; q[qt++] = ni; }
      };
      if (x > 0) tryN(i - 1);
      if (x + 1 < W) tryN(i + 1);
      if (y > 0) tryN(i - W);
      if (y + 1 < H) tryN(i + W);
    }
  }

  // Fast RGB-guided mask feather & re-threshold so mask boundaries hug exact RGB silhouettes.
  const I = rgbToLuma(rgb, W, H);
  const P = new Float32Array(n);
  const II = new Float32Array(n);
  const IP = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const keep = closed[i]! >= 128 && !peeled[i] ? 1 : 0;
    P[i] = keep;
    const g = I[i]!;
    II[i] = g * g;
    IP[i] = g * keep;
  }

  const tmp = new Float32Array(n);
  const ones = new Float32Array(n).fill(1);
  const area = new Float32Array(n);
  const sI = new Float32Array(n), sP = new Float32Array(n), sII = new Float32Array(n), sIP = new Float32Array(n);
  boxSum(ones, W, H, radius, area, tmp);
  boxSum(I, W, H, radius, sI, tmp);
  boxSum(P, W, H, radius, sP, tmp);
  boxSum(II, W, H, radius, sII, tmp);
  boxSum(IP, W, H, radius, sIP, tmp);

  const a = new Float32Array(n), b = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const inv = 1 / Math.max(1, area[i]!);
    const mI = sI[i]! * inv, mP = sP[i]! * inv;
    const vI = Math.max(0, sII[i]! * inv - mI * mI);
    const cIP = sIP[i]! * inv - mI * mP;
    a[i] = cIP / (vI + 0.004);
    b[i] = mP - a[i]! * mI;
  }
  const sA = new Float32Array(n), sB = new Float32Array(n);
  boxSum(a, W, H, radius, sA, tmp);
  boxSum(b, W, H, radius, sB, tmp);

  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const inv = 1 / Math.max(1, area[i]!);
    const score = (sA[i]! * I[i]! + sB[i]!) * inv;
    out[i] = score >= 0.48 && !peeled[i] ? 255 : 0;
  }
  return out;
}

/**
 * Automatic foreground object/person segmentation without an external detector:
 * separates the near salient foreground from the background via Otsu inverse-depth thresholding
 * + border-seeded background flood-fill, then snaps edges to RGB silhouettes.
 */
function salientDepthObjectMask(
  rgb: Uint8Array,
  depth: Float32Array,
  W: number,
  H: number,
  bgGap: number,
  refineRadius: number,
): Uint8Array | null {
  const n = W * H;
  let qMin = Infinity, qMax = -Infinity, validCnt = 0;
  for (let i = 0; i < n; i++) {
    const z = depth[i]!;
    if (!(z > 0)) continue;
    const q = 1 / z;
    if (q < qMin) qMin = q;
    if (q > qMax) qMax = q;
    validCnt++;
  }
  if (validCnt < 64 || qMax - qMin < 1e-4) return null;

  // 64-bin Otsu threshold in inverse-depth space (splits near subject/object from distant background)
  const BINS = 64;
  const hist = new Float64Array(BINS);
  const invSpan = (BINS - 1) / (qMax - qMin);
  for (let i = 0; i < n; i++) {
    const z = depth[i]!;
    if (!(z > 0)) continue;
    const b = Math.min(BINS - 1, Math.max(0, Math.floor((1 / z - qMin) * invSpan)));
    hist[b]!++;
  }
  let totalMean = 0;
  for (let b = 0; b < BINS; b++) totalMean += b * hist[b]!;
  let wBg = 0, sumBg = 0, bestVar = -1, bestBin = BINS >> 1;
  for (let b = 0; b < BINS - 1; b++) {
    wBg += hist[b]!;
    if (wBg === 0) continue;
    const wFg = validCnt - wBg;
    if (wFg === 0) break;
    sumBg += b * hist[b]!;
    const mBg = sumBg / wBg;
    const mFg = (totalMean - sumBg) / wFg;
    const between = wBg * wFg * (mBg - mFg) * (mBg - mFg);
    if (between > bestVar) { bestVar = between; bestBin = b; }
  }
  const qThr = qMin + (bestBin + 0.5) / invSpan;
  const zThr = 1 / qThr;

  // Border-seeded background flood-fill: any border pixel at or behind zThr propagates across
  // smooth background regions so foreground objects sitting near the frame edge aren't accidentally cut.
  const bg = new Uint8Array(n);
  const queue = new Int32Array(n);
  let qh = 0, qt = 0;
  const seed = (idx: number) => {
    if (bg[idx]) return;
    const z = depth[idx]!;
    if (!(z > 0) || z >= zThr * 0.96) { bg[idx] = 1; queue[qt++] = idx; }
  };
  for (let x = 0; x < W; x++) { seed(x); seed((H - 1) * W + x); }
  for (let y = 1; y < H - 1; y++) { seed(y * W); seed(y * W + W - 1); }

  const stepJump = bgGap * 0.65;
  while (qh < qt) {
    const i = queue[qh++]!;
    const z0 = depth[i]!;
    const y = Math.floor(i / W), x = i - y * W;
    const tryN = (ni: number) => {
      if (bg[ni]) return;
      const z1 = depth[ni]!;
      if (!(z1 > 0)) { bg[ni] = 1; queue[qt++] = ni; return; }
      if (z1 >= zThr * 0.96) { bg[ni] = 1; queue[qt++] = ni; return; }
      if (z0 > 0 && z1 >= zThr * 0.85 && Math.abs(z1 - z0) / (z1 < z0 ? z1 : z0) <= stepJump) {
        bg[ni] = 1; queue[qt++] = ni;
      }
    };
    if (x > 0) tryN(i - 1);
    if (x + 1 < W) tryN(i + 1);
    if (y > 0) tryN(i - W);
    if (y + 1 < H) tryN(i + W);
  }

  const raw = new Uint8Array(n);
  let fgCnt = 0;
  for (let i = 0; i < n; i++) {
    if (!bg[i] && depth[i]! > 0) { raw[i] = 255; fgCnt++; }
  }
  const frac = fgCnt / n;
  // Reject degenerate masks (< 1.5% noise or > 94% entire scene with no background separation)
  if (frac < 0.015 || frac > 0.94) return null;
  return refineMaskWithRgbDepth(raw, rgb, depth, W, H, refineRadius, bgGap);
}

/**
 * Unified object + person auto-masking:
 *  - Refines an incoming YOLO/SAM person+object mask to crisp RGB + depth edges, OR
 *  - Automatically segments any foreground object/person from depth + border flood-fill when
 *    no external mask is present (e.g. non-COCO objects or detector miss).
 */
export function autoForegroundMask(
  rgb: Uint8Array,
  depth: Float32Array,
  W: number,
  H: number,
  externalMask?: Uint8Array | null,
  opts: AutoMaskOptions = {},
): Uint8Array | null {
  const mode = opts.mode ?? "auto";
  if (mode === "off") return null;
  const bgGap = opts.bgDepthGap ?? 0.14;
  const radius = opts.refineRadius ?? 3;

  const hasExternal = !!(externalMask && externalMask.some((v) => v >= 128));
  if (mode !== "salient-depth" && hasExternal && externalMask) {
    return refineMaskWithRgbDepth(externalMask, rgb, depth, W, H, radius, bgGap);
  }
  if (mode === "refine-only") return null;
  return salientDepthObjectMask(rgb, depth, W, H, bgGap, radius);
}

/**
 * Online temporal mask stabilizer with hysteresis: eliminates frame-to-frame edge chatter and
 * brief single-frame detector dropouts without introducing motion blur.
 */
export class TemporalMaskStabilizer {
  private prob: Float32Array | null = null;
  constructor(
    private readonly alpha = 0.65,
    private readonly loThreshold = 0.35,
    private readonly hiThreshold = 0.55,
  ) {}

  reset(): void { this.prob = null; }

  apply(mask: Uint8Array): Uint8Array {
    const n = mask.length;
    const out = new Uint8Array(n);
    if (!this.prob || this.prob.length !== n) {
      this.prob = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const v = mask[i]! >= 128 ? 1 : 0;
        this.prob[i] = v;
        out[i] = v ? 255 : 0;
      }
      return out;
    }
    const p = this.prob;
    const a = this.alpha, b = 1 - a;
    for (let i = 0; i < n; i++) {
      const wasOn = p[i]! >= 0.5;
      const next = a * (mask[i]! >= 128 ? 1 : 0) + b * p[i]!;
      p[i] = next;
      const isOn = wasOn ? next >= this.loThreshold : next >= this.hiThreshold;
      out[i] = isOn ? 255 : 0;
    }
    return out;
  }
}
