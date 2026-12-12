/**
 * Direct-to-ARES Live Volumetric Video Encoder (Quest 3 + optional paired S26 Ultra hero camera
 * via nLode).
 *
 * Turns live calibrated RGB + metric/neural depth + segmentation mask streams directly into a
 * playable, temporally-compressed `.ares` file (closed VP9/AV1 texture video GOPs + meshopt
 * geometry GOPs) with bounded RAM and optional capture-assist sidecars for HQ offline mastering.
 *
 * Key capabilities:
 *  1. Hybrid metric depth fusion (`fuseHybridDepth`): locks sharp neural disparity (`nlode`
 *     ZipDepth / DepthAnything) onto Quest 3's metric environment depth via tiled robust affine
 *     fitting (`fitTileField` / `evalTileField`), preserving sharp subject edges in true metres.
 *  2. Cross-view metric anchoring: when a paired phone hero camera (e.g. Galaxy S26 Ultra over
 *     nLode) provides crisp neural depth without its own metric depth sensor, Quest's metric 3D
 *     surface is projected into the phone's calibrated view to anchor the phone's depth in metres.
 *  3. Causal depth stabilization (`CausalDepthStabilizer`): zero-latency online motion-gated EMA
 *     that removes frame-to-frame depth shimmer without ghosting fast hand/body motion.
 *  4. Single-view fixed-topology sheets (`sheets: true`, I+P temporal delta compression + draw-time
 *     `relief.*` silhouette discard) OR moving/dual-view world-space volumetric mesh assembly with
 *     projective surface ownership (true 3D wrap-around + sharper S26 Ultra hero angles without
 *     Z-fighting) packed into a single stacked RGB24 video texture atlas (zero UV charting cost).
 *  5. Optional capture-assist sidecar bundle (`assistDir`): saves per-frame poses, intrinsics,
 *     16-bit millimetre depth, and masks so offline mastering can skip COLMAP completely.
 */
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import type { EncodeMeshFrame } from "./geometry-encode.js";
import { fitTileField, evalTileField, type FitKind } from "./depth-metric.js";
import { BACKDROP, DepthHistogram, cutEdgeCount, mergeMeshes, reliefDiscard, resampleMap } from "./depth-mesh.js";
import { resampleMask } from "./depth-layers.js";
import { MeshClipWriter, type MeshClipWriterResult } from "./muxer.js";
import type { HwAccelMode, TexCodec } from "./texture-video.js";
import { encodeRawTextureGop } from "./video-frames.js";
import {
  camToWorld,
  projectToCamera,
  type CalibratedCamera,
  type CameraIntrinsics,
  type CameraPose,
  type Vec3,
} from "./capture-calib.js";
import {
  autoForegroundMask,
  detectStraightSegments,
  enforceStraightLines,
  estimateParallaxDepth,
  guidedDepthRefine,
  TemporalMaskStabilizer,
  type AutoMaskOptions,
} from "./depth-refine.js";

/* ------------------------------------------------------------------------------------------------ */
/* Depth decoding & hybrid metric fusion                                                             */

/** Input depth map: float32 metres, or uint16 millimetres (0 = invalid). */
export type MetricDepthInput = Float32Array | Uint16Array;
/** Input neural depth/disparity: float32, or compact uint8 [0..255] (nlode ZipDepth output). */
export type NeuralDepthInput = Float32Array | Uint8Array;

export interface HybridDepthOptions {
  /** Minimum valid depth in metres. Default 0.25. */
  near?: number;
  /** Maximum valid depth in metres. Default 4.5. */
  far?: number;
  /** How a standalone neural map (no metric target) is interpreted: "disparity" (1=near) or "linear" (1=near). Default "disparity". */
  neuralKind?: FitKind;
  /** Minimum matched valid samples required for tiled metric fusion. Default 48. */
  minSamples?: number;
}

export interface HybridDepthResult {
  /** Metric depth in metres (0 = invalid / masked out). */
  depth: Float32Array;
  /** True when neural depth was successfully locked onto metric sensor depth via tiled fitting. */
  fused: boolean;
  /** Winning affine model when fused ("disparity" or "linear"), null otherwise. */
  kind: FitKind | null;
  /** Median residual in metres (global fit / tiled fit) when fused. */
  medresGlobal: number;
  medresTiled: number;
}

/** Convert float32 metres or uint16 millimetres into sanitized float32 metres (0 = invalid). */
export function decodeMetricDepth(input: MetricDepthInput, count: number, near = 0.1, far = 20): Float32Array {
  if (input.length < count) throw new Error(`decodeMetricDepth: got ${input.length} values, need ${count}`);
  const out = new Float32Array(count);
  if (input instanceof Uint16Array) {
    for (let i = 0; i < count; i++) {
      const mm = input[i]!;
      if (mm === 0) continue;
      const m = mm * 0.001;
      if (m >= near && m <= far) out[i] = m;
    }
  } else {
    for (let i = 0; i < count; i++) {
      const m = input[i]!;
      if (Number.isFinite(m) && m >= near && m <= far) out[i] = m;
    }
  }
  return out;
}

/** Convert float32 or uint8 [0..255] neural disparity/depth into float32 (uint8 normalized to [0..1]). */
export function decodeNeuralDepth(input: NeuralDepthInput, count: number): Float32Array {
  if (input.length < count) throw new Error(`decodeNeuralDepth: got ${input.length} values, need ${count}`);
  const out = new Float32Array(count);
  if (input instanceof Uint8Array) {
    for (let i = 0; i < count; i++) out[i] = input[i]! / 255;
  } else {
    for (let i = 0; i < count; i++) {
      const v = input[i]!;
      out[i] = Number.isFinite(v) ? v : 0;
    }
  }
  return out;
}

/**
 * Fuse crisp relative neural depth (e.g. nLode ZipDepth) onto a metric sensor depth map (e.g. Quest
 * 3 environment depth or projected cross-view metric depth) via tiled locally-affine robust fitting.
 *
 * Falls back cleanly when only one depth source is available or overlap samples are sparse.
 */
export function fuseHybridDepth(
  metricInput: MetricDepthInput | null | undefined,
  neuralInput: NeuralDepthInput | null | undefined,
  W: number,
  H: number,
  mask?: Uint8Array | null,
  opts: HybridDepthOptions = {},
): HybridDepthResult {
  const P = W * H;
  const near = opts.near ?? 0.25;
  const far = opts.far ?? 4.5;
  const metric = metricInput ? decodeMetricDepth(metricInput, P, near * 0.5, far * 2) : null;
  const neural = neuralInput ? decodeNeuralDepth(neuralInput, P) : null;

  const valid = new Uint8Array(P);
  if (mask) {
    if (mask.length < P) throw new Error(`fuseHybridDepth: mask holds ${mask.length} bytes, need ${P}`);
    for (let i = 0; i < P; i++) valid[i] = mask[i]! >= 128 ? 1 : 0;
  } else {
    valid.fill(1);
  }

  if (metric && neural) {
    const minSamples = opts.minSamples ?? Math.min(120, Math.max(24, Math.floor(P / 128)));
    const tile = Math.max(16, Math.round((72 * W) / 848));
    const stride = W >= 320 ? 2 : 1;
    const field = fitTileField(neural, metric, valid, W, H, {
      tile,
      stride,
      minN: Math.min(40, Math.max(12, Math.floor(minSamples / 2))),
      fullN: Math.min(200, Math.max(48, minSamples * 2)),
      minSamples,
    });
    if (field) {
      const fused = evalTileField(field, neural, valid);
      for (let i = 0; i < P; i++) {
        if (!valid[i]) { fused[i] = 0; continue; }
        let z = fused[i]!;
        if (!(z >= near && z <= far)) {
          const zm = metric[i]!;
          z = zm >= near && zm <= far ? zm : z > 0 ? Math.min(far, Math.max(near, z)) : 0;
        }
        fused[i] = z;
      }
      return {
        depth: fused,
        fused: true,
        kind: field.kind,
        medresGlobal: field.medresGlobal,
        medresTiled: field.medresTiled,
      };
    }
  }

  if (metric) {
    const out = new Float32Array(P);
    for (let i = 0; i < P; i++) {
      if (!valid[i]) continue;
      const z = metric[i]!;
      if (z > 0) out[i] = Math.min(far, Math.max(near, z));
    }
    return { depth: out, fused: false, kind: null, medresGlobal: 0, medresTiled: 0 };
  }

  if (neural) {
    const out = new Float32Array(P);
    const disp = (opts.neuralKind ?? "disparity") === "disparity";
    let dMin = Infinity, dMax = -Infinity;
    for (let i = 0; i < P; i++) {
      if (!valid[i]) continue;
      const v = neural[i]!;
      if (v < dMin) dMin = v;
      if (v > dMax) dMax = v;
    }
    const span = dMax > dMin + 1e-6 ? dMax - dMin : 1;
    const alreadyNorm = dMin >= 0 && dMax <= 1.0001;
    for (let i = 0; i < P; i++) {
      if (!valid[i]) continue;
      const raw = neural[i]!;
      const d = Math.min(1, Math.max(0, alreadyNorm ? raw : (raw - dMin) / span));
      out[i] = disp ? 1 / (d / near + (1 - d) / far) : near + (1 - d) * (far - near);
    }
    return { depth: out, fused: false, kind: null, medresGlobal: 0, medresTiled: 0 };
  }

  throw new Error("fuseHybridDepth: at least one of metricDepth or neuralDepth is required");
}

/* ------------------------------------------------------------------------------------------------ */
/* Online causal depth stabilizer                                                                    */

/**
 * Zero-future-latency per-pixel temporal depth smoother for live volumetric video.
 * Smooths small sensor jitter while snapping immediately across real motion / silhouette jumps.
 */
export class CausalDepthStabilizer {
  private prev: Float32Array | null = null;
  constructor(
    /** EMA weight for incoming depth (0..1; higher = less smoothing, more responsive). Default 0.5. */
    private readonly alpha = 0.5,
    /** Relative depth jump above which smoothing resets immediately (prevents ghosting). Default 0.06. */
    private readonly jumpThreshold = 0.06,
  ) {}

  reset(): void { this.prev = null; }

  apply(depth: Float32Array): Float32Array {
    const n = depth.length;
    const out = new Float32Array(n);
    if (!this.prev || this.prev.length !== n) {
      out.set(depth);
      this.prev = out.slice();
      return out;
    }
    const p = this.prev;
    const a = this.alpha, b = 1 - a, thr = this.jumpThreshold;
    for (let i = 0; i < n; i++) {
      const z = depth[i]!;
      const zp = p[i]!;
      if (!(z > 0)) {
        out[i] = 0;
        p[i] = 0;
      } else if (!(zp > 0)) {
        out[i] = z;
        p[i] = z;
      } else {
        const rel = Math.abs(z - zp) / (z < zp ? z : zp);
        const s = rel > thr ? z : a * z + b * zp;
        out[i] = s;
        p[i] = s;
      }
    }
    return out;
  }
}

/* ------------------------------------------------------------------------------------------------ */
/* RGB24 resizing & stacked dual-view atlas packing                                                  */

/** Area/bilinear resize of an RGB24 frame into a destination sub-rectangle inside a target RGB24 buffer. */
function blitResizeRgb24(
  src: Uint8Array, srcW: number, srcH: number,
  dst: Uint8Array, dstW: number, dstX: number, dstY: number, boxW: number, boxH: number,
): void {
  if (src.length < srcW * srcH * 3) throw new Error(`blitResizeRgb24: src holds ${src.length} bytes, need ${srcW * srcH * 3}`);
  // Fast zero-resample copy path when dimensions match native camera resolution!
  if (srcW === boxW && srcH === boxH) {
    if (dstX === 0 && dstW === boxW) {
      dst.set(src.subarray(0, srcW * srcH * 3), dstY * dstW * 3);
      return;
    }
    const rowBytes = srcW * 3;
    for (let y = 0; y < srcH; y++) {
      dst.set(src.subarray(y * rowBytes, (y + 1) * rowBytes), ((dstY + y) * dstW + dstX) * 3);
    }
    return;
  }
  const sx = srcW / boxW, sy = srcH / boxH;
  for (let y = 0; y < boxH; y++) {
    const fy = (y + 0.5) * sy - 0.5;
    const y0 = Math.max(0, Math.min(srcH - 1, Math.floor(fy)));
    const y1 = Math.min(srcH - 1, y0 + 1);
    const wy = Math.max(0, Math.min(1, fy - y0));
    const iy = 1 - wy;
    const dstRow = ((dstY + y) * dstW + dstX) * 3;
    const r0 = y0 * srcW * 3, r1 = y1 * srcW * 3;
    for (let x = 0; x < boxW; x++) {
      const fx = (x + 0.5) * sx - 0.5;
      const x0 = Math.max(0, Math.min(srcW - 1, Math.floor(fx)));
      const x1 = Math.min(srcW - 1, x0 + 1);
      const wx = Math.max(0, Math.min(1, fx - x0));
      const ix = 1 - wx;
      const w00 = ix * iy, w10 = wx * iy, w01 = ix * wy, w11 = wx * wy;
      const p00 = r0 + x0 * 3, p10 = r0 + x1 * 3, p01 = r1 + x0 * 3, p11 = r1 + x1 * 3;
      const o = dstRow + x * 3;
      dst[o]     = Math.round(src[p00]! * w00 + src[p10]! * w10 + src[p01]! * w01 + src[p11]! * w11);
      dst[o + 1] = Math.round(src[p00 + 1]! * w00 + src[p10 + 1]! * w10 + src[p01 + 1]! * w01 + src[p11 + 1]! * w11);
      dst[o + 2] = Math.round(src[p00 + 2]! * w00 + src[p10 + 2]! * w10 + src[p01 + 2]! * w01 + src[p11 + 2]! * w11);
    }
  }
}

/**
 * Pack one (full frame) or two (stacked top=primary, bottom=hero) RGB24 views into a single
 * `texWidth x texHeight` RGB24 texture atlas frame ready for `encodeRawTextureGop`.
 * Passing a single `texSize` keeps square `texSize x texSize` packing.
 */
export function packAtlasFrame(
  primaryRgb: Uint8Array, primaryW: number, primaryH: number,
  texWidth: number,
  hero?: { rgb: Uint8Array; width: number; height: number } | null,
  texHeight = texWidth,
): Uint8Array {
  const out = new Uint8Array(texWidth * texHeight * 3);
  if (!hero) {
    blitResizeRgb24(primaryRgb, primaryW, primaryH, out, texWidth, 0, 0, texWidth, texHeight);
    return out;
  }
  const half = texHeight >> 1;
  blitResizeRgb24(primaryRgb, primaryW, primaryH, out, texWidth, 0, 0, texWidth, half);
  blitResizeRgb24(hero.rgb, hero.width, hero.height, out, texWidth, 0, half, texWidth, texHeight - half);
  return out;
}

/* ------------------------------------------------------------------------------------------------ */
/* World-space calibrated relief & dual-view volumetric mesh assembly                                */

export interface ViewInput {
  /** Calibrated camera (intrinsics matching the depth map resolution, plus ARES world pose). */
  camera: CalibratedCamera;
  /** RGB24 frame (`rgbWidth * rgbHeight * 3`). Defaults to `camera.intrinsics.width x height`. */
  rgb: Uint8Array;
  rgbWidth?: number;
  rgbHeight?: number;
  /** Optional metric sensor depth (`depthW * depthH`, metres float32 or millimetres uint16). */
  metricDepth?: MetricDepthInput | null;
  /** Optional neural depth/disparity (`depthW * depthH`, float32 or uint8 [0..255]). */
  neuralDepth?: NeuralDepthInput | null;
  /** Depth map width/height (defaults to `camera.intrinsics.width x height`). */
  depthWidth?: number;
  depthHeight?: number;
  /** Optional subject segmentation mask (`maskW * maskH`, 0..255, foreground >= 128). */
  mask?: Uint8Array | null;
  maskWidth?: number;
  maskHeight?: number;
}

export interface DualViewAssemblyOptions {
  gridW: number;
  gridH: number;
  heroGridW?: number;
  heroGridH?: number;
  near: number;
  far: number;
  /** Relative depth jump across a cell edge marking a silhouette cut. Default 0.08. */
  edge?: number;
  /** Fixed-topology single-view sheet mode (I+P compression + renderer `relief.*` discard). */
  sheets?: boolean;
  /** Texture atlas square edge (used for half-texel UV seam clamping in dual-view mode). Default 1024. */
  texSize?: number;
  /**
   * How hero (S26 Ultra) overlaps with primary (Quest):
   *  - "best-angle" (default): hero owns regions it views better (or occluded from Quest), and Quest
   *    drops its redundant interior overlap triangles so there is zero Z-fighting.
   *  - "fill": keep 100% of Quest triangles and only add hero triangles where Quest is occluded or
   *    missing coverage.
   */
  heroPriority?: "best-angle" | "fill";
  /** Metric depth agreement tolerance (metres) for classifying two views as seeing the same surface. Default 0.045. */
  overlapToleranceMeters?: number;
  /** Preference multiplier for hero viewing cosine over primary in "best-angle" mode. Default 1.15. */
  heroAngleBias?: number;
  /** Optional per-camera silhouette hysteresis states. */
  primaryHysteresis?: { state: Uint8Array; primed: boolean };
  heroHysteresis?: { state: Uint8Array; primed: boolean };
  /** Apply RGB-guided inverse-depth edge refinement. Default true. */
  refineDepth?: boolean;
  /** Enforce projective 3D straight-line collinearity (headset metric, parallax, or pixel-inferred). Default true. */
  straightLines?: boolean;
  /** Optional sparse multi-frame parallax depth anchors (pDW x pDH, metres) from `estimateParallaxDepth`. */
  parallaxAnchors?: Float32Array | null;
  /** Auto-masking mode ("auto" | "refine-only" | "salient-depth" | "off"). Default "refine-only". */
  autoMask?: AutoMaskOptions["mode"];
  /** Optional per-camera temporal mask stabilizers. */
  primaryMaskStab?: TemporalMaskStabilizer | null;
  heroMaskStab?: TemporalMaskStabilizer | null;
}

interface UnprojectedGrid {
  gridW: number;
  gridH: number;
  /** Scaled intrinsics on the grid lattice. */
  intrinsics: CameraIntrinsics;
  pose: CameraPose;
  /** Metric depth on the grid (0 = invalid / masked out). */
  depth: Float32Array;
  /** Mask on the grid (0..255). */
  mask: Uint8Array | null;
  /** World-space positions (n * 3). */
  positions: Float32Array;
  /** Atlas UVs (n * 2). */
  uvs: Float32Array;
  /** Per-vertex cosine between local surface normal and ray back to camera [0..1]. */
  facingCos: Float32Array;
}

/** Resample a metric depth map (0 = invalid) onto a gridW x gridH lattice without bleeding zeros across silhouettes. */
function resampleMetricGrid(depth: Float32Array, W: number, H: number, gridW: number, gridH: number): Float32Array {
  if (W === gridW && H === gridH) return depth.slice(0, W * H);
  const out = new Float32Array(gridW * gridH);
  const rx = W / gridW, ry = H / gridH;
  for (let y = 0; y < gridH; y++) {
    const y0 = Math.min(H - 1, Math.floor(y * ry));
    const y1 = Math.max(y0 + 1, Math.min(H, Math.ceil((y + 1) * ry)));
    const yc = Math.min(H - 1, Math.floor((y + 0.5) * ry));
    for (let x = 0; x < gridW; x++) {
      if (rx <= 1 && ry <= 1) {
        out[y * gridW + x] = depth[yc * W + Math.min(W - 1, Math.floor((x + 0.5) * rx))]!;
        continue;
      }
      const x0 = Math.min(W - 1, Math.floor(x * rx));
      const x1 = Math.max(x0 + 1, Math.min(W, Math.ceil((x + 1) * rx)));
      let sum = 0, cnt = 0, total = 0;
      for (let sy = y0; sy < y1; sy++) {
        const row = sy * W;
        for (let sx = x0; sx < x1; sx++) {
          total++;
          const z = depth[row + sx]!;
          if (z > 0) { sum += z; cnt++; }
        }
      }
      if (cnt * 2 >= total && cnt > 0) out[y * gridW + x] = sum / cnt;
    }
  }
  return out;
}

/** Unproject a calibrated metric depth grid into ARES world coordinates + per-vertex camera-facing cosine. */
function unprojectCalibratedGrid(
  cam: CalibratedCamera,
  depth: Float32Array,
  mask: Uint8Array | null,
  gridW: number,
  gridH: number,
  vOffset: number,
  vScale: number,
  texSize: number,
  parkBackdrop?: number,
): UnprojectedGrid {
  const n = gridW * gridH;
  const sx = gridW / cam.intrinsics.width;
  const sy = gridH / cam.intrinsics.height;
  const K: CameraIntrinsics = {
    width: gridW,
    height: gridH,
    fx: cam.intrinsics.fx * sx,
    fy: cam.intrinsics.fy * sy,
    cx: cam.intrinsics.cx * sx,
    cy: cam.intrinsics.cy * sy,
  };
  const ifx = 1 / K.fx, ify = 1 / K.fy;
  const positions = new Float32Array(n * 3);
  const uvs = new Float32Array(n * 2);
  // Half-texel clamp inside the assigned atlas band prevents bilinear bleeding across the dual-view seam.
  const bandH = Math.max(2, Math.round(texSize * vScale));
  const vPad = 0.5 / bandH;
  const vSpan = Math.max(1e-4, 1 - 2 * vPad);

  const R = cam.pose.R_c2w;
  const px = cam.pose.position[0], py = cam.pose.position[1], pz = cam.pose.position[2];

  for (let y = 0; y < gridH; y++) {
    const vn = (y + 0.5) / gridH;
    const vAtlas = vOffset + (vPad + vn * vSpan) * vScale;
    const ry = (y + 0.5 - K.cy) * ify;
    const row = y * gridW;
    for (let x = 0; x < gridW; x++) {
      const i = row + x;
      uvs[i * 2] = (x + 0.5) / gridW;
      uvs[i * 2 + 1] = vAtlas;
      const rx = (x + 0.5 - K.cx) * ifx;
      let z = depth[i]!;
      if (parkBackdrop && (!(z > 0) || (mask && mask[i]! < 128))) z = parkBackdrop;
      if (z > 0) {
        const cx = rx * z, cy = ry * z, cz = z;
        positions[i * 3]     = px + R[0] * cx + R[1] * cy + R[2] * cz;
        positions[i * 3 + 1] = py + R[3] * cx + R[4] * cy + R[5] * cz;
        positions[i * 3 + 2] = pz + R[6] * cx + R[7] * cy + R[8] * cz;
      }
    }
  }

  // Estimate per-vertex surface facing score (cosine with ray back to camera) in camera-local space.
  const facingCos = new Float32Array(n);
  for (let y = 0; y < gridH; y++) {
    const row = y * gridW;
    for (let x = 0; x < gridW; x++) {
      const i = row + x;
      const zc = depth[i]!;
      if (!(zc > 0)) continue;
      const xl = x > 0 && depth[i - 1]! > 0 ? i - 1 : i;
      const xr = x + 1 < gridW && depth[i + 1]! > 0 ? i + 1 : i;
      const yu = y > 0 && depth[i - gridW]! > 0 ? i - gridW : i;
      const yd = y + 1 < gridH && depth[i + gridW]! > 0 ? i + gridW : i;
      if (xl === xr || yu === yd) { facingCos[i] = 0.5; continue; }
      const dxd = ((xr - row + 0.5 - K.cx) * depth[xr]! - (xl - row + 0.5 - K.cx) * depth[xl]!) * ifx;
      const dxy = (y + 0.5 - K.cy) * (depth[xr]! - depth[xl]!) * ify;
      const dxz = depth[xr]! - depth[xl]!;
      const dyx = (x + 0.5 - K.cx) * (depth[yd]! - depth[yu]!) * ifx;
      const dyy = ((Math.floor(yd / gridW) + 0.5 - K.cy) * depth[yd]! - (Math.floor(yu / gridW) + 0.5 - K.cy) * depth[yu]!) * ify;
      const dyz = depth[yd]! - depth[yu]!;
      // Normal = (dP/dy) x (dP/dx) points back toward the camera (-Z_opencv).
      const nx = dyy * dxz - dyz * dxy;
      const ny = dyz * dxd - dyx * dxz;
      const nz = dyx * dxy - dyy * dxd;
      const nLen = Math.hypot(nx, ny, nz);
      if (!(nLen > 1e-9)) { facingCos[i] = 0.5; continue; }
      const vx = -((x + 0.5 - K.cx) * ifx * zc), vy = -((y + 0.5 - K.cy) * ify * zc), vz = -zc;
      const vLen = Math.hypot(vx, vy, vz);
      facingCos[i] = Math.max(0, Math.min(1, Math.abs(nx * vx + ny * vy + nz * vz) / (nLen * vLen)));
    }
  }

  return { gridW, gridH, intrinsics: K, pose: cam.pose, depth, mask, positions, uvs, facingCos };
}

/**
 * Project Quest's metric 3D points into the hero phone's pixel space to synthesize metric depth
 * anchors for cross-view neural depth calibration (allows a phone with only RGB + ZipDepth to be
 * locked onto exact Quest world metres!).
 */
export function projectMetricAnchorsToCamera(
  sourceGrid: UnprojectedGrid,
  targetCam: CalibratedCamera,
  targetW: number,
  targetH: number,
): Float32Array {
  const out = new Float32Array(targetW * targetH);
  const sx = targetW / targetCam.intrinsics.width;
  const sy = targetH / targetCam.intrinsics.height;
  const scaledTarget: CalibratedCamera = {
    id: targetCam.id,
    pose: targetCam.pose,
    intrinsics: {
      width: targetW,
      height: targetH,
      fx: targetCam.intrinsics.fx * sx,
      fy: targetCam.intrinsics.fy * sy,
      cx: targetCam.intrinsics.cx * sx,
      cy: targetCam.intrinsics.cy * sy,
    },
  };
  const n = sourceGrid.gridW * sourceGrid.gridH;
  const pos = sourceGrid.positions;
  const depth = sourceGrid.depth;
  const mask = sourceGrid.mask;
  // Splat each projected 3D point onto a small neighborhood (radius 1) keeping nearest z, so sparse
  // grid points give dense coverage for `fitTileField`.
  for (let i = 0; i < n; i++) {
    if (!(depth[i]! > 0) || (mask && mask[i]! < 128)) continue;
    const proj = projectToCamera(scaledTarget, [pos[i * 3]!, pos[i * 3 + 1]!, pos[i * 3 + 2]!]);
    if (!proj) continue;
    const u = Math.round(proj[0]), v = Math.round(proj[1]), z = proj[2];
    if (u < 0 || u >= targetW || v < 0 || v >= targetH) continue;
    for (let dy = -1; dy <= 1; dy++) {
      const yy = v + dy;
      if (yy < 0 || yy >= targetH) continue;
      const row = yy * targetW;
      for (let dx = -1; dx <= 1; dx++) {
        const xx = u + dx;
        if (xx < 0 || xx >= targetW) continue;
        const idx = row + xx;
        const cur = out[idx]!;
        if (cur === 0 || z < cur) out[idx] = z;
      }
    }
  }
  return out;
}

/** Build a compacted silhouette-culled mesh from an unprojected calibrated grid, with optional per-vertex keep mask. */
function buildCulledGridMesh(
  g: UnprojectedGrid,
  edge: number,
  vertexDrop?: Uint8Array | null,
  hysteresis?: { state: Uint8Array; primed: boolean } | null,
): EncodeMeshFrame {
  const { gridW, gridH, depth, mask, positions, uvs } = g;
  const n = gridW * gridH;
  const E = cutEdgeCount(gridW, gridH);
  const cutAt = hysteresis && hysteresis.state.length >= E ? hysteresis.state : new Uint8Array(E);
  const lo = edge * 0.67, hi = edge * 1.5, held = !!(hysteresis && hysteresis.primed);
  const H0 = (gridW - 1) * gridH, D0 = H0 + gridW * (gridH - 1);

  const decide = (e: number, a: number, b: number) => {
    const za = depth[a]!, zb = depth[b]!;
    if (!(za > 0 && zb > 0)) { cutAt[e] = 1; return; }
    const r = Math.abs(za - zb) / (za < zb ? za : zb);
    cutAt[e] = held ? (r > hi ? 1 : r < lo ? 0 : cutAt[e]!) : r > edge ? 1 : 0;
  };
  for (let y = 0; y < gridH; y++) for (let x = 0; x + 1 < gridW; x++) decide(y * (gridW - 1) + x, y * gridW + x, y * gridW + x + 1);
  for (let y = 0; y + 1 < gridH; y++) for (let x = 0; x < gridW; x++) decide(H0 + y * gridW + x, y * gridW + x, (y + 1) * gridW + x);
  for (let y = 0; y + 1 < gridH; y++) for (let x = 0; x + 1 < gridW; x++) decide(D0 + y * (gridW - 1) + x, y * gridW + x + 1, (y + 1) * gridW + x);
  if (hysteresis) hysteresis.primed = true;

  const numCells = (gridW - 1) * (gridH - 1);
  const keptTris: number[] = [];
  const vertOk = (v: number) => depth[v]! > 0 && (!mask || mask[v]! >= 128);

  for (let y = 0; y < gridH - 1; y++) {
    for (let x = 0; x < gridW - 1; x++) {
      const cell = y * (gridW - 1) + x;
      const a = y * gridW + x, b = a + 1, c = a + gridW, d = c + 1;
      const diag = cutAt[D0 + cell]!;
      // Triangle 0: (a, c, b)
      if (vertOk(a) && vertOk(c) && vertOk(b) && !(diag || cutAt[H0 + y * gridW + x] || cutAt[y * (gridW - 1) + x])) {
        if (!vertexDrop || !(vertexDrop[a] && vertexDrop[c] && vertexDrop[b])) keptTris.push(a, c, b);
      }
      // Triangle 1: (b, c, d)
      if (vertOk(b) && vertOk(c) && vertOk(d) && !(diag || cutAt[(y + 1) * (gridW - 1) + x] || cutAt[H0 + y * gridW + x + 1])) {
        if (!vertexDrop || !(vertexDrop[b] && vertexDrop[c] && vertexDrop[d])) keptTris.push(b, c, d);
      }
    }
  }
  void numCells;

  const remap = new Int32Array(n).fill(-1);
  const outIdx = new Uint32Array(keptTris.length);
  let vn = 0;
  for (let i = 0; i < keptTris.length; i++) {
    const v = keptTris[i]!;
    let r = remap[v]!;
    if (r < 0) { r = vn++; remap[v] = r; }
    outIdx[i] = r;
  }
  const outPos = new Float32Array(vn * 3);
  const outUv = new Float32Array(vn * 2);
  for (let v = 0; v < n; v++) {
    const r = remap[v]!;
    if (r < 0) continue;
    outPos[r * 3] = positions[v * 3]!;
    outPos[r * 3 + 1] = positions[v * 3 + 1]!;
    outPos[r * 3 + 2] = positions[v * 3 + 2]!;
    outUv[r * 2] = uvs[v * 2]!;
    outUv[r * 2 + 1] = uvs[v * 2 + 1]!;
  }
  return { positions: outPos, uvs: outUv, indices: outIdx };
}

/** Build fixed-topology full grid index buffer (matching depth-mesh.ts winding). */
function fullGridIndices(gridW: number, gridH: number): Uint32Array {
  const indices = new Uint32Array((gridW - 1) * (gridH - 1) * 6);
  let k = 0;
  for (let y = 0; y < gridH - 1; y++) {
    for (let x = 0; x < gridW - 1; x++) {
      const a = y * gridW + x, b = a + 1, c = a + gridW, d = c + 1;
      indices[k++] = a; indices[k++] = c; indices[k++] = b;
      indices[k++] = b; indices[k++] = c; indices[k++] = d;
    }
  }
  return indices;
}

/** Sample metric depth + facing score from a grid at floating-point pixel coordinates (u, v). */
function sampleGridAt(g: UnprojectedGrid, u: number, v: number): { z: number; cos: number } | null {
  const x = Math.round(u - 0.5), y = Math.round(v - 0.5);
  if (x < 0 || x >= g.gridW || y < 0 || y >= g.gridH) return null;
  const idx = y * g.gridW + x;
  const z = g.depth[idx]!;
  if (!(z > 0) || (g.mask && g.mask[idx]! < 128)) return null;
  return { z, cos: g.facingCos[idx]! };
}

export interface AssembledVolumetricFrame {
  mesh: EncodeMeshFrame;
  primaryDepth: Float32Array;
  primaryMask: Uint8Array | null;
  primaryFused: boolean;
  primaryMedresTiled: number;
  primaryTriangles: number;
  straightLinesEnforced: number;
  straightLineMode: "headset-metric" | "parallax-inferred" | "pixel-inferred" | "off";
  heroDepth?: Float32Array;
  heroFused?: boolean;
  heroMedresTiled?: number;
  heroTriangles: number;
  /** True when the frame used fixed-topology single-view sheet mode. */
  isSheet: boolean;
}

/** Resize RGB24 cleanly to target W x H (zero-copy when already matching). */
function rgbAtResolution(rgb: Uint8Array, srcW: number, srcH: number, dstW: number, dstH: number): Uint8Array {
  if (srcW === dstW && srcH === dstH) return rgb;
  const out = new Uint8Array(dstW * dstH * 3);
  blitResizeRgb24(rgb, srcW, srcH, out, dstW, 0, 0, dstW, dstH);
  return out;
}

/**
 * Assemble one single-view or dual-view (Quest 3 + S26 Ultra hero) metric volumetric video frame.
 */
export function buildVolumetricCaptureFrame(
  primary: ViewInput,
  hero: ViewInput | null,
  opts: DualViewAssemblyOptions,
  stabilizers?: { primary?: CausalDepthStabilizer | null; hero?: CausalDepthStabilizer | null },
  cachedSheetIndices?: Uint32Array | null,
): AssembledVolumetricFrame {
  const edge = opts.edge ?? 0.08;
  const texSize = opts.texSize ?? 1024;
  const pDW = primary.depthWidth ?? primary.camera.intrinsics.width;
  const pDH = primary.depthHeight ?? primary.camera.intrinsics.height;
  const pRgbW = primary.rgbWidth ?? primary.camera.intrinsics.width;
  const pRgbH = primary.rgbHeight ?? primary.camera.intrinsics.height;
  const pRgbD = rgbAtResolution(primary.rgb, pRgbW, pRgbH, pDW, pDH);

  const rawPMask = primary.mask
    ? ((primary.maskWidth ?? pDW) === pDW && (primary.maskHeight ?? pDH) === pDH
      ? primary.mask
      : resampleMask(primary.mask, primary.maskWidth ?? pDW, primary.maskHeight ?? pDH, pDW, pDH))
    : null;

  // Use Quest metric depth if present, else optional multi-frame parallax anchors to lock neural scale.
  const primaryMetricSource: MetricDepthInput | null | undefined =
    primary.metricDepth ?? (opts.parallaxAnchors ?? null);
  const pFused = fuseHybridDepth(primaryMetricSource, primary.neuralDepth, pDW, pDH, rawPMask, {
    near: opts.near,
    far: opts.far,
  });

  // Object & person auto-masking (refines YOLO masks to RGB+depth edges, or extracts salient object automatically).
  let pMaskFull = rawPMask;
  const maskMode = opts.autoMask ?? "refine-only";
  if (maskMode !== "off") {
    const auto = autoForegroundMask(pRgbD, pFused.depth, pDW, pDH, rawPMask, { mode: maskMode });
    if (auto) pMaskFull = opts.primaryMaskStab ? opts.primaryMaskStab.apply(auto) : auto;
  }

  // Depth accuracy refinement: RGB-guided inverse-depth edge snapping + 3D straight-line collinearity.
  let pDepthRefined = pFused.depth;
  if (opts.refineDepth !== false && pDW >= 32 && pDH >= 32) {
    pDepthRefined = guidedDepthRefine(pDepthRefined, pRgbD, pDW, pDH, pMaskFull, {
      near: opts.near,
      far: opts.far,
    });
  }

  let straightLinesEnforced = 0;
  let straightLineMode: AssembledVolumetricFrame["straightLineMode"] = "off";
  if (opts.straightLines !== false && pDW >= 32 && pDH >= 32) {
    const segs = detectStraightSegments(pRgbD, pDW, pDH);
    if (segs.length) {
      const hasHeadsetMetric = !!primary.metricDepth;
      const guide = hasHeadsetMetric
        ? decodeMetricDepth(primary.metricDepth!, pDW * pDH, opts.near * 0.5, opts.far * 2)
        : (opts.parallaxAnchors ?? null);
      const sl = enforceStraightLines(pDepthRefined, pRgbD, pDW, pDH, segs, {
        metricGuide: guide,
        guideSource: hasHeadsetMetric ? "headset-metric" : "parallax-inferred",
        near: opts.near,
        far: opts.far,
      });
      pDepthRefined = sl.depth;
      straightLinesEnforced = sl.segmentsEnforced;
      straightLineMode = sl.mode;
    } else {
      straightLineMode = primary.metricDepth ? "headset-metric" : (opts.parallaxAnchors ? "parallax-inferred" : "pixel-inferred");
    }
  }

  let pGridDepth = resampleMetricGrid(pDepthRefined, pDW, pDH, opts.gridW, opts.gridH);
  if (stabilizers?.primary) pGridDepth = stabilizers.primary.apply(pGridDepth);
  const pGridMask = pMaskFull ? resampleMask(pMaskFull, pDW, pDH, opts.gridW, opts.gridH) : null;

  // Single-view fixed-topology sheets path -> enables ultra-compact I+P temporal delta compression!
  if (!hero && opts.sheets) {
    const pGrid = unprojectCalibratedGrid(
      primary.camera, pGridDepth, pGridMask, opts.gridW, opts.gridH,
      0, 1, texSize, opts.far * BACKDROP,
    );
    const indices = cachedSheetIndices ?? fullGridIndices(opts.gridW, opts.gridH);
    return {
      mesh: { positions: pGrid.positions, uvs: pGrid.uvs, indices },
      primaryDepth: pDepthRefined,
      primaryMask: pMaskFull,
      primaryFused: pFused.fused,
      primaryMedresTiled: pFused.medresTiled,
      primaryTriangles: indices.length / 3,
      straightLinesEnforced,
      straightLineMode,
      heroTriangles: 0,
      isSheet: true,
    };
  }

  const vScalePrimary = hero ? 0.5 : 1.0;
  const pGrid = unprojectCalibratedGrid(
    primary.camera, pGridDepth, pGridMask, opts.gridW, opts.gridH,
    0, vScalePrimary, texSize,
  );

  if (!hero) {
    const mesh = buildCulledGridMesh(pGrid, edge, null, opts.primaryHysteresis);
    return {
      mesh,
      primaryDepth: pDepthRefined,
      primaryMask: pMaskFull,
      primaryFused: pFused.fused,
      primaryMedresTiled: pFused.medresTiled,
      primaryTriangles: mesh.indices.length / 3,
      straightLinesEnforced,
      straightLineMode,
      heroTriangles: 0,
      isSheet: false,
    };
  }

  // Dual-view mode: calibrate hero depth (using hero metric depth if available, OR cross-view
  // projected Quest metric anchors so a phone running only RGB + ZipDepth gets exact Quest metres!).
  const hDW = hero.depthWidth ?? hero.camera.intrinsics.width;
  const hDH = hero.depthHeight ?? hero.camera.intrinsics.height;
  const hRgbW = hero.rgbWidth ?? hero.camera.intrinsics.width;
  const hRgbH = hero.rgbHeight ?? hero.camera.intrinsics.height;
  const hRgbD = rgbAtResolution(hero.rgb, hRgbW, hRgbH, hDW, hDH);
  const rawHMask = hero.mask
    ? ((hero.maskWidth ?? hDW) === hDW && (hero.maskHeight ?? hDH) === hDH
      ? hero.mask
      : resampleMask(hero.mask, hero.maskWidth ?? hDW, hero.maskHeight ?? hDH, hDW, hDH))
    : null;

  let hMetric: MetricDepthInput | null | undefined = hero.metricDepth;
  if (!hMetric && hero.neuralDepth) {
    const projected = projectMetricAnchorsToCamera(pGrid, hero.camera, hDW, hDH);
    let validProj = 0;
    for (let i = 0; i < projected.length; i++) if (projected[i]! > 0) validProj++;
    if (validProj >= 32) hMetric = projected;
  }

  const hFused = fuseHybridDepth(hMetric, hero.neuralDepth, hDW, hDH, rawHMask, {
    near: opts.near,
    far: opts.far,
  });
  let hMaskFull = rawHMask;
  if (maskMode !== "off") {
    const autoH = autoForegroundMask(hRgbD, hFused.depth, hDW, hDH, rawHMask, { mode: maskMode });
    if (autoH) hMaskFull = opts.heroMaskStab ? opts.heroMaskStab.apply(autoH) : autoH;
  }
  let hDepthRefined = hFused.depth;
  if (opts.refineDepth !== false && hDW >= 32 && hDH >= 32) {
    hDepthRefined = guidedDepthRefine(hDepthRefined, hRgbD, hDW, hDH, hMaskFull, {
      near: opts.near,
      far: opts.far,
    });
  }
  const hGridW = opts.heroGridW ?? opts.gridW;
  const hGridH = opts.heroGridH ?? opts.gridH;
  let hGridDepth = resampleMetricGrid(hDepthRefined, hDW, hDH, hGridW, hGridH);
  if (stabilizers?.hero) hGridDepth = stabilizers.hero.apply(hGridDepth);
  const hGridMask = hMaskFull ? resampleMask(hMaskFull, hDW, hDH, hGridW, hGridH) : null;

  const hGrid = unprojectCalibratedGrid(
    hero.camera, hGridDepth, hGridMask, hGridW, hGridH,
    0.5, 0.5, texSize,
  );

  // Projective surface ownership: eliminate Z-fighting where both cameras see the same surface,
  // while keeping 100% of hero wrap-around / occluded geometry AND preferring S26 Ultra where it
  // has a better viewing angle.
  const priority = opts.heroPriority ?? "best-angle";
  const tol = opts.overlapToleranceMeters ?? 0.045;
  const heroBias = opts.heroAngleBias ?? 1.15;
  const pCamGrid: CalibratedCamera = { id: primary.camera.id, intrinsics: pGrid.intrinsics, pose: pGrid.pose };
  const hCamGrid: CalibratedCamera = { id: hero.camera.id, intrinsics: hGrid.intrinsics, pose: hGrid.pose };

  const heroDrop = new Uint8Array(hGridW * hGridH);
  const primaryDrop = priority === "best-angle" ? new Uint8Array(opts.gridW * opts.gridH) : null;

  for (let i = 0; i < hGridW * hGridH; i++) {
    if (!(hGrid.depth[i]! > 0) || (hGrid.mask && hGrid.mask[i]! < 128)) continue;
    const pWorld: Vec3 = [hGrid.positions[i * 3]!, hGrid.positions[i * 3 + 1]!, hGrid.positions[i * 3 + 2]!];
    const proj = projectToCamera(pCamGrid, pWorld);
    if (!proj) continue;
    const hit = sampleGridAt(pGrid, proj[0], proj[1]);
    if (!hit) continue; // Outside primary frustum or mask -> KEEP hero (wrap-around!)
    if (Math.abs(proj[2] - hit.z) > tol) continue; // Occluded behind or closer detail -> KEEP hero!
    // Same physical surface seen by both cameras:
    if (priority === "fill") {
      heroDrop[i] = 1;
    } else if (hGrid.facingCos[i]! * heroBias < hit.cos) {
      heroDrop[i] = 1; // Primary has a strictly better view angle here -> drop hero overlap.
    }
  }

  if (primaryDrop) {
    for (let i = 0; i < opts.gridW * opts.gridH; i++) {
      if (!(pGrid.depth[i]! > 0) || (pGrid.mask && pGrid.mask[i]! < 128)) continue;
      const pWorld: Vec3 = [pGrid.positions[i * 3]!, pGrid.positions[i * 3 + 1]!, pGrid.positions[i * 3 + 2]!];
      const proj = projectToCamera(hCamGrid, pWorld);
      if (!proj) continue;
      const hit = sampleGridAt(hGrid, proj[0], proj[1]);
      if (!hit) continue;
      if (Math.abs(proj[2] - hit.z) > tol) continue;
      // Leave a small hysteresis band (+0.04) so the seam triangle ring stays watertight.
      if (hit.cos * heroBias > pGrid.facingCos[i]! + 0.04) primaryDrop[i] = 1;
    }
  }

  const pMesh = buildCulledGridMesh(pGrid, edge, primaryDrop, opts.primaryHysteresis);
  const hMesh = buildCulledGridMesh(hGrid, edge, heroDrop, opts.heroHysteresis);
  const merged = pMesh.indices.length && hMesh.indices.length
    ? mergeMeshes(pMesh, hMesh)
    : (hMesh.indices.length ? hMesh : pMesh);

  return {
    mesh: merged,
    primaryDepth: pDepthRefined,
    primaryMask: pMaskFull,
    primaryFused: pFused.fused,
    primaryMedresTiled: pFused.medresTiled,
    primaryTriangles: pMesh.indices.length / 3,
    straightLinesEnforced,
    straightLineMode,
    heroDepth: hDepthRefined,
    heroFused: hFused.fused,
    heroMedresTiled: hFused.medresTiled,
    heroTriangles: hMesh.indices.length / 3,
    isSheet: false,
  };
}

/* ------------------------------------------------------------------------------------------------ */
/* Streaming Direct-to-ARES Live Volumetric Video Encoder                                            */

export interface LiveCaptureOptions {
  /** Output `.ares` file path. */
  out: string;
  fps: number;
  gopLength?: number;
  quantBitsPos?: number;
  /** Texture atlas square resolution (must be even). Default 1024. */
  texSize?: number;
  /** Optional explicit rectangular texture width/height (must be even; overrides `texSize` for zero-copy native camera frames). */
  texWidth?: number;
  texHeight?: number;
  /** Video texture codec: "vp9" or "av1". Default "vp9". */
  codec?: TexCodec;
  /** Video texture CRF. Default 28. */
  crf?: number;
  /** Optional hardware encoder preference ("none" | "auto" | "nvenc" | "qsv" | "amf"). Default "auto". */
  hwaccel?: HwAccelMode;
  /** Disable video texture encoding (geometry-only `.ares`). Default false. */
  noTexture?: boolean;
  /** Primary mesh grid dimensions. Defaults 160x160. */
  gridW?: number;
  gridH?: number;
  /** Optional hero mesh grid dimensions (defaults to gridW x gridH). */
  heroGridW?: number;
  heroGridH?: number;
  /** Valid depth range in metres. Defaults near=0.25, far=4.5. */
  near?: number;
  far?: number;
  /** Relative depth silhouette threshold. Default 0.08. */
  edge?: number;
  /**
   * Fixed-topology single-camera sheets mode: keeps identical topology across every frame so
   * `MeshClipWriter` writes ultra-compact I+P position-delta frames, with draw-time silhouette
   * discard via `relief.*` metadata. Automatically disabled if a hero camera is supplied or the
   * camera pose moves across frames. Default false.
   */
  sheets?: boolean;
  /** Dual-view overlap priority ("best-angle" | "fill"). Default "best-angle". */
  heroPriority?: "best-angle" | "fill";
  /** Causal depth smoothing alpha (0 = off / disable stabilizer, 0.1..1.0 = EMA weight). Default 0.55. */
  stabilizeAlpha?: number;
  /** Apply RGB-guided inverse-depth edge snapping. Default true. */
  refineDepth?: boolean;
  /** Enforce 3D straight-line collinearity (headset metric depth, parallax, or pixel-inferred). Default true. */
  straightLines?: boolean;
  /** Triangulate multi-frame epipolar parallax anchors when camera moves without headset metric depth. Default true. */
  parallaxRefine?: boolean;
  /** Auto-masking mode ("auto" | "refine-only" | "salient-depth" | "off"). Default "refine-only". */
  autoMask?: AutoMaskOptions["mode"];
  /** Center the finalized clip around its bounding-box origin (zero re-encode cost). Default true. */
  center?: boolean;
  /** Optional capture-assist sidecar directory for HQ offline mastering (skips COLMAP). */
  assistDir?: string;
  /** Also write raw full-res hero RGB frames into `assistDir` for offline multi-view re-texturing. Default false. */
  saveAssistRgb?: boolean;
  /** Extra superblock metadata keys. */
  meta?: Record<string, string>;
}

export interface LiveCaptureFrame {
  /** Capture timestamp in milliseconds (Quest time base). */
  timestampMs?: number;
  primary: ViewInput;
  /** Optional synchronized secondary hero camera (e.g. Galaxy S26 Ultra via nLode). */
  hero?: ViewInput | null;
}

export interface AssistFrameEntry {
  index: number;
  timestampMs: number;
  primary: {
    id: string;
    intrinsics: CameraIntrinsics;
    pose: CameraPose;
    fused: boolean;
    medresTiled: number;
    depthFile: string;
    maskFile?: string;
  };
  hero?: {
    id: string;
    intrinsics: CameraIntrinsics;
    pose: CameraPose;
    fused: boolean;
    medresTiled: number;
    depthFile: string;
    maskFile?: string;
    rgbFile?: string;
    rgbWidth?: number;
    rgbHeight?: number;
  };
}

export interface LiveCaptureResult extends MeshClipWriterResult {
  out: string;
  dualViewFrames: number;
  fusedPrimaryFrames: number;
  fusedHeroFrames: number;
  straightLinesEnforcedTotal: number;
  parallaxAnchoredFrames: number;
  assistManifest?: string;
}

function posesClose(a: CameraPose, b: CameraPose): boolean {
  const dp = Math.hypot(
    a.position[0] - b.position[0],
    a.position[1] - b.position[1],
    a.position[2] - b.position[2],
  );
  if (dp > 0.01) return false;
  for (let i = 0; i < 9; i++) if (Math.abs(a.R_c2w[i]! - b.R_c2w[i]!) > 0.02) return false;
  return true;
}

function encodeDepthU16Mm(depth: Float32Array): Uint16Array {
  const out = new Uint16Array(depth.length);
  for (let i = 0; i < depth.length; i++) {
    const z = depth[i]!;
    if (z > 0) out[i] = Math.min(65535, Math.max(1, Math.round(z * 1000)));
  }
  return out;
}

/**
 * Direct-to-ARES streaming volumetric video encoder.
 * Accepts live frames one at a time via `pushFrame()`, flushes closed geometry + texture video
 * GOPs continuously via `MeshClipWriter`, and finalizes a playable `.ares` file on `finish()`.
 */
export class LiveVolumetricEncoder {
  private readonly gopLength: number;
  private readonly texWidth: number;
  private readonly texHeight: number;
  private readonly codec: TexCodec;
  private readonly crf: number;
  private readonly hwaccel: HwAccelMode;
  private readonly gridW: number;
  private readonly gridH: number;
  private readonly heroGridW: number;
  private readonly heroGridH: number;
  private readonly near: number;
  private readonly far: number;
  private readonly edge: number;
  private readonly sheetsRequested: boolean;
  private readonly center: boolean;

  private readonly primaryStab: CausalDepthStabilizer | null;
  private readonly heroStab: CausalDepthStabilizer | null;
  private readonly primaryMaskStab: TemporalMaskStabilizer;
  private readonly heroMaskStab: TemporalMaskStabilizer;
  private readonly primaryHyst: { state: Uint8Array; primed: boolean };
  private readonly heroHyst: { state: Uint8Array; primed: boolean };
  private readonly sheetIndices: Uint32Array | null;
  private readonly depthHist: DepthHistogram;
  private prevParallaxRef: { rgb: Uint8Array; width: number; height: number; camera: CalibratedCamera } | null = null;
  private straightLinesEnforcedTotal = 0;
  private lastStraightLineMode = "off";
  private parallaxAnchoredFrames = 0;

  private pendingMeshes: EncodeMeshFrame[] = [];
  private pendingAtlas: Uint8Array[] = [];
  private gopQueue: Promise<void> = Promise.resolve();
  private inFlightGops = 0;
  private gopError: Error | null = null;
  private gopTag = 0;
  private frameIndex = 0;
  private dualViewFrames = 0;
  private fusedPrimaryFrames = 0;
  private fusedHeroFrames = 0;
  private firstPrimaryCamera: CalibratedCamera | null = null;
  private stationaryPrimary = true;
  private allFramesSheet = true;
  private fgMin: [number, number, number] = [Infinity, Infinity, Infinity];
  private fgMax: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  private hasFgBounds = false;
  private assistEntries: AssistFrameEntry[] = [];
  private finished = false;
  private aborted = false;

  private constructor(
    private readonly opts: LiveCaptureOptions,
    private readonly writer: MeshClipWriter,
    private readonly workDir: string,
    texWidth: number,
    texHeight: number,
  ) {
    this.gopLength = Math.max(1, opts.gopLength ?? 30);
    this.texWidth = texWidth;
    this.texHeight = texHeight;
    this.codec = opts.codec ?? "vp9";
    this.crf = opts.crf ?? 28;
    this.hwaccel = opts.hwaccel ?? "auto";
    this.gridW = opts.gridW ?? 160;
    this.gridH = opts.gridH ?? 160;
    this.heroGridW = opts.heroGridW ?? this.gridW;
    this.heroGridH = opts.heroGridH ?? this.gridH;
    this.near = opts.near ?? 0.25;
    this.far = opts.far ?? 4.5;
    this.edge = opts.edge ?? 0.08;
    this.sheetsRequested = !!opts.sheets;
    this.center = opts.center !== false;

    const alpha = opts.stabilizeAlpha ?? 0.55;
    this.primaryStab = alpha > 0 && alpha < 1 ? new CausalDepthStabilizer(alpha) : null;
    this.heroStab = alpha > 0 && alpha < 1 ? new CausalDepthStabilizer(alpha) : null;
    this.primaryMaskStab = new TemporalMaskStabilizer();
    this.heroMaskStab = new TemporalMaskStabilizer();
    this.primaryHyst = { state: new Uint8Array(cutEdgeCount(this.gridW, this.gridH)), primed: false };
    this.heroHyst = { state: new Uint8Array(cutEdgeCount(this.heroGridW, this.heroGridH)), primed: false };
    this.sheetIndices = this.sheetsRequested ? fullGridIndices(this.gridW, this.gridH) : null;
    this.depthHist = new DepthHistogram(this.near, this.far);
  }

  static async open(opts: LiveCaptureOptions): Promise<LiveVolumetricEncoder> {
    const texSize = Math.max(64, (opts.texSize ?? 1024) & ~1);
    const texWidth = Math.max(64, ((opts.texWidth ?? texSize) & ~1));
    const texHeight = Math.max(64, ((opts.texHeight ?? texSize) & ~1));
    const codec = opts.codec ?? "vp9";
    await mkdir(dirname(opts.out), { recursive: true });
    if (opts.assistDir) await mkdir(opts.assistDir, { recursive: true });
    const workDir = await mkdtemp(join(tmpdir(), "ares-live-"));
    const writer = await MeshClipWriter.open({
      out: opts.out,
      fps: opts.fps,
      gopLength: opts.gopLength ?? 30,
      quantBitsPos: opts.quantBitsPos ?? 14,
      textureVideo: opts.noTexture
        ? undefined
        : { fourcc: codec === "av1" ? "AV01" : "VP09", width: texWidth, height: texHeight },
    });
    return new LiveVolumetricEncoder(opts, writer, workDir, texWidth, texHeight);
  }

  get pushedFrames(): number { return this.frameIndex; }

  /** Ingest one live calibrated capture frame (primary Quest + optional S26 Ultra hero). */
  async pushFrame(frame: LiveCaptureFrame): Promise<{
    frameIndex: number;
    primaryTriangles: number;
    heroTriangles: number;
    primaryFused: boolean;
    heroFused: boolean;
    straightLinesEnforced: number;
    straightLineMode: string;
    parallaxAnchors: number;
    flushedGop: boolean;
  }> {
    if (this.finished) throw new Error("LiveVolumetricEncoder: already finished");
    const idx = this.frameIndex++;
    const hasHero = !!frame.hero;
    if (hasHero) this.dualViewFrames++;

    if (!this.firstPrimaryCamera) {
      this.firstPrimaryCamera = {
        id: frame.primary.camera.id,
        intrinsics: { ...frame.primary.camera.intrinsics },
        pose: { R_c2w: [...frame.primary.camera.pose.R_c2w], position: [...frame.primary.camera.pose.position] },
      };
    } else if (this.stationaryPrimary && !posesClose(this.firstPrimaryCamera.pose, frame.primary.camera.pose)) {
      this.stationaryPrimary = false;
    }

    // Multi-frame epipolar parallax anchoring when moving without headset metric depth.
    let parallaxAnchors: Float32Array | null = null;
    let parallaxCount = 0;
    const pDW = frame.primary.depthWidth ?? frame.primary.camera.intrinsics.width;
    const pDH = frame.primary.depthHeight ?? frame.primary.camera.intrinsics.height;
    const pRgbW = frame.primary.rgbWidth ?? frame.primary.camera.intrinsics.width;
    const pRgbH = frame.primary.rgbHeight ?? frame.primary.camera.intrinsics.height;
    const pRgbForParallax = this.opts.parallaxRefine !== false && !frame.primary.metricDepth
      ? rgbAtResolution(frame.primary.rgb, pRgbW, pRgbH, pDW, pDH)
      : null;
    if (pRgbForParallax && this.prevParallaxRef && this.prevParallaxRef.width === pDW && this.prevParallaxRef.height === pDH) {
      const px = estimateParallaxDepth(
        this.prevParallaxRef.rgb, pRgbForParallax,
        this.prevParallaxRef.camera, frame.primary.camera,
        pDW, pDH, { near: this.near, far: this.far },
      );
      if (px) {
        parallaxAnchors = px.anchors;
        parallaxCount = px.anchorCount;
        this.parallaxAnchoredFrames++;
      }
    }
    if (pRgbForParallax) {
      const baselineFromRef = this.prevParallaxRef
        ? Math.hypot(
            frame.primary.camera.pose.position[0] - this.prevParallaxRef.camera.pose.position[0],
            frame.primary.camera.pose.position[1] - this.prevParallaxRef.camera.pose.position[1],
            frame.primary.camera.pose.position[2] - this.prevParallaxRef.camera.pose.position[2],
          )
        : Infinity;
      // Keep a parallax reference frame until the camera translates >= 4 cm so slow motion still builds baseline!
      if (!this.prevParallaxRef || baselineFromRef >= 0.04) {
        this.prevParallaxRef = {
          rgb: pRgbForParallax.slice(),
          width: pDW,
          height: pDH,
          camera: {
            id: frame.primary.camera.id,
            intrinsics: { ...frame.primary.camera.intrinsics },
            pose: { R_c2w: [...frame.primary.camera.pose.R_c2w], position: [...frame.primary.camera.pose.position] },
          },
        };
      }
    }

    const useSheets = this.sheetsRequested && !hasHero && this.stationaryPrimary;
    const assembled = buildVolumetricCaptureFrame(
      frame.primary,
      frame.hero ?? null,
      {
        gridW: this.gridW,
        gridH: this.gridH,
        heroGridW: this.heroGridW,
        heroGridH: this.heroGridH,
        near: this.near,
        far: this.far,
        edge: this.edge,
        sheets: useSheets,
        texSize: this.texHeight,
        heroPriority: this.opts.heroPriority ?? "best-angle",
        primaryHysteresis: this.primaryHyst,
        heroHysteresis: this.heroHyst,
        refineDepth: this.opts.refineDepth,
        straightLines: this.opts.straightLines,
        parallaxAnchors,
        autoMask: this.opts.autoMask,
        primaryMaskStab: this.primaryMaskStab,
        heroMaskStab: this.heroMaskStab,
      },
      { primary: this.primaryStab, hero: this.heroStab },
      this.sheetIndices,
    );
    if (!assembled.isSheet) this.allFramesSheet = false;
    if (assembled.primaryFused) this.fusedPrimaryFrames++;
    if (assembled.heroFused) this.fusedHeroFrames++;
    this.straightLinesEnforcedTotal += assembled.straightLinesEnforced;
    this.lastStraightLineMode = assembled.straightLineMode;

    // Track depth distribution & foreground bounds for single-view relief framing.
    if (assembled.isSheet) {
      const d = assembled.primaryDepth;
      const fake = new Float32Array(d.length * 3);
      for (let i = 0; i < d.length; i++) if (d[i]! > 0) fake[i * 3 + 2] = -d[i]!;
      this.depthHist.add(fake);
      // Track foreground-only AABB (ignoring backdrop-parked vertices) so centering puts the subject at origin.
      const camPos = frame.primary.camera.pose.position;
      const fwd: Vec3 = [frame.primary.camera.pose.R_c2w[2], frame.primary.camera.pose.R_c2w[5], frame.primary.camera.pose.R_c2w[8]];
      const cutDepth = this.far * 1.25;
      const pos = assembled.mesh.positions;
      for (let i = 0; i < pos.length; i += 3) {
        const x = pos[i]!, y = pos[i + 1]!, z = pos[i + 2]!;
        const dz = (x - camPos[0]) * fwd[0] + (y - camPos[1]) * fwd[1] + (z - camPos[2]) * fwd[2];
        if (dz > 0 && dz <= cutDepth) {
          this.hasFgBounds = true;
          if (x < this.fgMin[0]) this.fgMin[0] = x;
          if (y < this.fgMin[1]) this.fgMin[1] = y;
          if (z < this.fgMin[2]) this.fgMin[2] = z;
          if (x > this.fgMax[0]) this.fgMax[0] = x;
          if (y > this.fgMax[1]) this.fgMax[1] = y;
          if (z > this.fgMax[2]) this.fgMax[2] = z;
        }
      }
    }

    this.pendingMeshes.push(assembled.mesh);
    if (!this.opts.noTexture) {
      const pW = frame.primary.rgbWidth ?? frame.primary.camera.intrinsics.width;
      const pH = frame.primary.rgbHeight ?? frame.primary.camera.intrinsics.height;
      const heroTex = frame.hero
        ? {
            rgb: frame.hero.rgb,
            width: frame.hero.rgbWidth ?? frame.hero.camera.intrinsics.width,
            height: frame.hero.rgbHeight ?? frame.hero.camera.intrinsics.height,
          }
        : null;
      this.pendingAtlas.push(packAtlasFrame(frame.primary.rgb, pW, pH, this.texWidth, heroTex, this.texHeight));
    }

    // Write capture-assist sidecar data if configured (lets offline HQ mastering skip COLMAP).
    if (this.opts.assistDir) {
      const tag = String(idx).padStart(6, "0");
      const pDepthFile = `frame-${tag}-primary-depth.u16`;
      const pDepthU16 = encodeDepthU16Mm(assembled.primaryDepth);
      await writeFile(join(this.opts.assistDir, pDepthFile), new Uint8Array(pDepthU16.buffer, pDepthU16.byteOffset, pDepthU16.byteLength));
      let pMaskFile: string | undefined;
      const savedMask = assembled.primaryMask ?? frame.primary.mask;
      if (savedMask) {
        pMaskFile = `frame-${tag}-primary-mask.u8`;
        await writeFile(join(this.opts.assistDir, pMaskFile), savedMask);
      }
      const entry: AssistFrameEntry = {
        index: idx,
        timestampMs: frame.timestampMs ?? Math.round((idx * 1000) / this.opts.fps),
        primary: {
          id: frame.primary.camera.id,
          intrinsics: { ...frame.primary.camera.intrinsics },
          pose: { R_c2w: [...frame.primary.camera.pose.R_c2w], position: [...frame.primary.camera.pose.position] },
          fused: assembled.primaryFused,
          medresTiled: assembled.primaryMedresTiled,
          depthFile: pDepthFile,
          ...(pMaskFile ? { maskFile: pMaskFile } : {}),
        },
      };
      if (frame.hero && assembled.heroDepth) {
        const hDepthFile = `frame-${tag}-hero-depth.u16`;
        const hDepthU16 = encodeDepthU16Mm(assembled.heroDepth);
        await writeFile(join(this.opts.assistDir, hDepthFile), new Uint8Array(hDepthU16.buffer, hDepthU16.byteOffset, hDepthU16.byteLength));
        let hMaskFile: string | undefined;
        if (frame.hero.mask) {
          hMaskFile = `frame-${tag}-hero-mask.u8`;
          await writeFile(join(this.opts.assistDir, hMaskFile), frame.hero.mask);
        }
        let hRgbFile: string | undefined;
        const hRgbW = frame.hero.rgbWidth ?? frame.hero.camera.intrinsics.width;
        const hRgbH = frame.hero.rgbHeight ?? frame.hero.camera.intrinsics.height;
        if (this.opts.saveAssistRgb) {
          hRgbFile = `frame-${tag}-hero-rgb.raw`;
          await writeFile(join(this.opts.assistDir, hRgbFile), frame.hero.rgb);
        }
        entry.hero = {
          id: frame.hero.camera.id,
          intrinsics: { ...frame.hero.camera.intrinsics },
          pose: { R_c2w: [...frame.hero.camera.pose.R_c2w], position: [...frame.hero.camera.pose.position] },
          fused: !!assembled.heroFused,
          medresTiled: assembled.heroMedresTiled ?? 0,
          depthFile: hDepthFile,
          ...(hMaskFile ? { maskFile: hMaskFile } : {}),
          ...(hRgbFile ? { rgbFile: hRgbFile, rgbWidth: hRgbW, rgbHeight: hRgbH } : {}),
        };
      }
      this.assistEntries.push(entry);
    }

    let flushedGop = false;
    if (this.gopError) throw this.gopError;
    if (this.pendingMeshes.length >= this.gopLength) {
      // Pipeline ffmpeg GOP encoding asynchronously so pushFrame never stalls for 1-2s on GOP boundaries.
      // Cap at 2 in-flight GOPs so memory stays tightly bounded.
      if (this.inFlightGops >= 2) await this.gopQueue;
      if (this.gopError) throw this.gopError;
      this.enqueueGopFlush();
      flushedGop = true;
    }

    return {
      frameIndex: idx,
      primaryTriangles: assembled.primaryTriangles,
      heroTriangles: assembled.heroTriangles,
      primaryFused: assembled.primaryFused,
      heroFused: !!assembled.heroFused,
      straightLinesEnforced: assembled.straightLinesEnforced,
      straightLineMode: assembled.straightLineMode,
      parallaxAnchors: parallaxCount,
      flushedGop,
    };
  }

  private enqueueGopFlush(): void {
    if (!this.pendingMeshes.length) return;
    const meshes = this.pendingMeshes;
    const atlas = this.pendingAtlas;
    const tag = this.gopTag++;
    this.pendingMeshes = [];
    this.pendingAtlas = [];
    this.inFlightGops++;

    // Start ffmpeg encoding IMMEDIATELY in parallel with upcoming frames, then serialize writer.writeGop in order!
    const texPromise: Promise<{ data: Uint8Array; isKey: boolean }[] | null> = !this.opts.noTexture && atlas.length
      ? encodeRawTextureGop({
          frames: atlas,
          width: this.texWidth,
          height: this.texHeight,
          fps: this.opts.fps,
          gopLength: this.gopLength,
          codec: this.codec,
          crf: this.crf,
          workDir: this.workDir,
          tag,
          hwaccel: this.hwaccel,
        }).then((g) => g.frames)
      : Promise.resolve(null);

    this.gopQueue = this.gopQueue.then(async () => {
      try {
        const texFrames = await texPromise;
        if (!this.aborted) this.writer.writeGop(meshes, texFrames);
      } catch (e) {
        if (!this.gopError) this.gopError = e instanceof Error ? e : new Error(String(e));
      } finally {
        this.inFlightGops--;
      }
    });
  }

  /** Flush final partial GOP, finalize `.ares`, write optional `assist.json`, and clean up scratch. */
  async finish(extraMeta: Record<string, string> = {}): Promise<LiveCaptureResult> {
    if (this.finished) throw new Error("LiveVolumetricEncoder: already finished");
    try {
      this.enqueueGopFlush();
      await this.gopQueue;
      if (this.gopError) throw this.gopError;
      this.finished = true;
      const bb = this.hasFgBounds && this.allFramesSheet
        ? { min: this.fgMin, max: this.fgMax }
        : this.writer.bounds();
      let translate: [number, number, number] = [0, 0, 0];
      if (this.center && bb) {
        translate = [
          -(bb.min[0] + bb.max[0]) * 0.5,
          -bb.min[1],
          -(bb.min[2] + bb.max[2]) * 0.5,
        ];
      }

      const meta: Record<string, string> = {
        "capture.mode": this.dualViewFrames > 0 ? "dual-view-live" : "single-view-live",
        "capture.source": this.dualViewFrames > 0 ? "quest3+nlode-hero" : "quest3-live",
        "world.up": "0,1,0",
        "capture.dualViewFrames": String(this.dualViewFrames),
        "capture.fusedPrimaryFrames": String(this.fusedPrimaryFrames),
        "capture.fusedHeroFrames": String(this.fusedHeroFrames),
        "capture.straightLineMode": this.lastStraightLineMode,
        "capture.straightLinesEnforced": String(this.straightLinesEnforcedTotal),
        "capture.parallaxAnchoredFrames": String(this.parallaxAnchoredFrames),
        "capture.autoMask": this.opts.autoMask ?? "refine-only",
        ...(this.opts.meta ?? {}),
        ...extraMeta,
      };

      // Emit renderer `relief.*` draw-time discard metadata ONLY when every frame used stationary
      // single-view fixed-topology sheets (moving / dual-view clips cull silhouettes in geometry).
      if (this.allFramesSheet && this.sheetsRequested && this.stationaryPrimary && this.firstPrimaryCamera && this.dualViewFrames === 0) {
        const cam = this.firstPrimaryCamera;
        const fovDeg = (2 * Math.atan(cam.intrinsics.height / 2 / cam.intrinsics.fy) * 180) / Math.PI;
        const disc = reliefDiscard(this.gridH, fovDeg, this.edge, this.far);
        const framing = this.depthHist.framing();
        const cPos: Vec3 = [
          cam.pose.position[0] + translate[0],
          cam.pose.position[1] + translate[1],
          cam.pose.position[2] + translate[2],
        ];
        const fwd: Vec3 = [cam.pose.R_c2w[2], cam.pose.R_c2w[5], cam.pose.R_c2w[8]];
        meta["relief.camera"] = cPos.map((v) => v.toFixed(5)).join(",");
        meta["relief.forward"] = fwd.map((v) => v.toFixed(5)).join(",");
        meta["relief.slope"] = disc.slope.toFixed(5);
        meta["relief.depthMax"] = disc.depthMax.toFixed(4);
        meta["relief.fov"] = fovDeg.toFixed(3);
        meta["relief.aspect"] = (cam.intrinsics.width / cam.intrinsics.height).toFixed(5);
        if (framing) {
          meta["relief.pivot"] = framing.pivot.toFixed(4);
          meta["relief.near"] = framing.near.toFixed(4);
          meta["relief.far"] = framing.far.toFixed(4);
        }
      }

      const res = this.writer.finish({ meta, translate });
      let assistManifest: string | undefined;
      if (this.opts.assistDir) {
        assistManifest = join(this.opts.assistDir, "assist.json");
        await writeFile(
          assistManifest,
          JSON.stringify(
            {
              schema: "ares.capture-assist.v1",
              aresFile: this.opts.out,
              coordinateSystem: "ares-yup-rh-meters",
              fps: this.opts.fps,
              translate,
              frameCount: this.frameIndex,
              dualViewFrames: this.dualViewFrames,
              frames: this.assistEntries,
            },
            null,
            2,
          ),
          "utf8",
        );
      }

      return {
        ...res,
        out: this.opts.out,
        dualViewFrames: this.dualViewFrames,
        fusedPrimaryFrames: this.fusedPrimaryFrames,
        fusedHeroFrames: this.fusedHeroFrames,
        straightLinesEnforcedTotal: this.straightLinesEnforcedTotal,
        parallaxAnchoredFrames: this.parallaxAnchoredFrames,
        ...(assistManifest ? { assistManifest } : {}),
      };
    } finally {
      await rm(this.workDir, { recursive: true, force: true });
    }
  }

  /** Abort an in-progress live capture and clean up temporary scratch files. */
  async abort(): Promise<void> {
    if (this.finished) return;
    this.finished = true;
    this.aborted = true;
    await this.gopQueue.catch(() => {});
    this.writer.abort();
    await rm(this.workDir, { recursive: true, force: true });
  }
}

export { resampleMap };
