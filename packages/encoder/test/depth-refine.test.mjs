import { test } from "node:test";
import assert from "node:assert/strict";
import {
  autoForegroundMask,
  camToWorld,
  detectStraightSegments,
  enforceStraightLines,
  estimateParallaxDepth,
  guidedDepthRefine,
  projectToCamera,
  TemporalMaskStabilizer,
} from "../dist/index.js";

function lookAt(eye, target) {
  const fz = [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]];
  const fl = Math.hypot(...fz);
  const z = fz.map((v) => v / fl);
  const up = [0, 1, 0];
  const rx = [z[1] * up[2] - z[2] * up[1], z[2] * up[0] - z[0] * up[2], z[0] * up[1] - z[1] * up[0]];
  const rl = Math.hypot(...rx);
  const x = rx.map((v) => v / rl);
  const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
  return { R_c2w: [x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]], position: eye };
}

test("guidedDepthRefine reduces depth noise and sharpens silhouettes along RGB edges", () => {
  const W = 96, H = 96;
  const rgb = new Uint8Array(W * H * 3);
  const gt = new Float32Array(W * H);
  const noisy = new Float32Array(W * H);

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      const inFg = x >= 24 && x < 72 && y >= 20 && y < 76;
      const zTrue = inFg ? 1.3 : 3.2;
      gt[i] = zTrue;
      // Sharp high-contrast RGB foreground vs background
      const c = inFg ? [230, 150, 90] : [25, 35, 55];
      rgb[i * 3] = c[0]; rgb[i * 3 + 1] = c[1]; rgb[i * 3 + 2] = c[2];
      // Add sensor noise on interior
      const n = Math.sin(x * 1.9 + y * 2.3) * 0.06;
      noisy[i] = zTrue + n;
    }
  }

  const refined = guidedDepthRefine(noisy, rgb, W, H, null, { radius: 4, eps: 0.002 });
  let errRaw = 0, errRef = 0, cnt = 0;
  for (let y = 26; y < 70; y++) {
    for (let x = 30; x < 66; x++) {
      const i = y * W + x;
      errRaw += Math.abs(noisy[i] - gt[i]);
      errRef += Math.abs(refined[i] - gt[i]);
      cnt++;
    }
  }
  assert.ok(errRef / cnt < (errRaw / cnt) * 0.45, `expected guided filter to cut noise >55%: raw=${errRaw / cnt}, ref=${errRef / cnt}`);
  // Verify edge contrast stays sharp across the vertical silhouette at x=23 vs x=25
  assert.ok(refined[48 * W + 25] < 1.5, "foreground edge stays near");
  assert.ok(refined[48 * W + 22] > 2.9, "background edge stays far");
});

test("detectStraightSegments + enforceStraightLines straightens bowed 3D edges using headset metric depth and pixel-only inference", () => {
  const W = 128, H = 96;
  const rgb = new Uint8Array(W * H * 3);
  const gt = new Float32Array(W * H);
  const bowedNeural = new Float32Array(W * H);
  const headsetMetric = new Float32Array(W * H);

  // Architectural wall/table horizontal edge at y=48: top half bright wall/table (tilted 3D plane: 1/z linear in x), bottom dark floor
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      const top = y < 48;
      const col = top ? [225, 220, 210] : [30, 34, 42];
      rgb[i * 3] = col[0]; rgb[i * 3 + 1] = col[1]; rgb[i * 3 + 2] = col[2];
      // Exact perspective straight line in 3D: 1/z ramps linearly from 1/1.2 to 1/2.4 across x
      const qTrue = (1 / 1.2) + ((1 / 2.4 - 1 / 1.2) * x) / (W - 1);
      const zTrue = top ? 1 / qTrue : 3.2;
      gt[i] = zTrue;
      // Simulated bowed neural depth (bends inward by up to +14 cm in middle!)
      const bow = top ? Math.sin((x / (W - 1)) * Math.PI) * 0.14 : 0;
      bowedNeural[i] = zTrue + bow;
      // Simulated noisy headset metric depth (unbiased straight line + +-1.5cm jitter)
      headsetMetric[i] = zTrue + Math.sin(x * 3.1 + y * 1.7) * 0.015;
    }
  }

  const segs = detectStraightSegments(rgb, W, H, { minLength: 20 });
  assert.ok(segs.length >= 1, "must detect the horizontal architectural edge");
  assert.ok(segs[0].length > 80, `expected long straight segment, got ${segs[0].length}`);

  // 1) Headset metric mode: recovers true straight 3D line in metres from noisy metric depth
  const resMetric = enforceStraightLines(bowedNeural, rgb, W, H, segs, {
    metricGuide: headsetMetric,
    guideSource: "headset-metric",
    blend: 0.9,
  });
  assert.equal(resMetric.mode, "headset-metric");
  assert.ok(resMetric.segmentsEnforced >= 1);
  assert.ok(resMetric.pixelsRefined > 80);

  let errBefore = 0, errAfterMetric = 0, nPts = 0;
  for (let x = 16; x < W - 16; x++) {
    const i = 46 * W + x; // just above the edge on the tilted plane
    errBefore += Math.abs(bowedNeural[i] - gt[i]);
    errAfterMetric += Math.abs(resMetric.depth[i] - gt[i]);
    nPts++;
  }
  assert.ok(
    errAfterMetric / nPts < (errBefore / nPts) * 0.35,
    `headset-metric straight-line fit should slash bow error: before=${(errBefore / nPts).toFixed(4)} after=${(errAfterMetric / nPts).toFixed(4)}`,
  );

  // 2) Pixel-inferred mode (no headset metric depth): removes local waviness along straight RGB edge
  const wavyNeural = new Float32Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const x = i % W;
    wavyNeural[i] = gt[i] + (Math.floor(i / W) < 48 ? Math.sin(x * 0.35) * 0.05 : 0);
  }
  const resPixel = enforceStraightLines(wavyNeural, rgb, W, H, segs, { blend: 0.9 });
  assert.equal(resPixel.mode, "pixel-inferred");
  assert.ok(resPixel.segmentsEnforced >= 1);
  let errWavy = 0, errAfterPixel = 0;
  for (let x = 16; x < W - 16; x++) {
    const i = 46 * W + x;
    errWavy += Math.abs(wavyNeural[i] - gt[i]);
    errAfterPixel += Math.abs(resPixel.depth[i] - gt[i]);
  }
  assert.ok(
    errAfterPixel < errWavy * 0.45,
    `pixel-inferred straight-line fit should cut wave error: before=${errWavy / nPts} after=${errAfterPixel / nPts}`,
  );
});

test("estimateParallaxDepth triangulates metric depth anchors from multi-frame camera motion", () => {
  const W = 96, H = 72;
  const K = { width: W, height: H, fx: 95, fy: 95, cx: W / 2, cy: H / 2 };
  const cam0 = { id: "c0", intrinsics: K, pose: lookAt([-0.08, 1.0, 0], [0, 1.0, -1.8]) };
  const cam1 = { id: "c1", intrinsics: K, pose: lookAt([0.08, 1.0, 0], [0, 1.0, -1.8]) };

  // Render a richly textured vertical plane at world z = -1.8 m from both camera viewpoints
  const renderPlane = (cam) => {
    const rgb = new Uint8Array(W * H * 3);
    const o = cam.pose.position;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const pCam = [(x + 0.5 - K.cx) / K.fx, (y + 0.5 - K.cy) / K.fy, 1];
        const pW = camToWorld(cam.pose, pCam);
        const dx = pW[0] - o[0], dy = pW[1] - o[1], dz = pW[2] - o[2];
        const t = (-1.8 - o[2]) / dz;
        const wx = o[0] + dx * t, wy = o[1] + dy * t;
        // Multi-frequency pseudo-random texture so 5x5 patches match uniquely along epipolar line
        const v1 = Math.sin(wx * 23.0 + Math.cos(wy * 19.0)) * 0.5 + 0.5;
        const v2 = Math.cos(wy * 31.0 - wx * 17.0) * 0.5 + 0.5;
        const v3 = ((Math.floor((wx + 5) * 9) + Math.floor((wy + 5) * 9)) & 1) ? 0.9 : 0.2;
        const i = (y * W + x) * 3;
        rgb[i] = Math.round((0.5 * v1 + 0.5 * v3) * 240);
        rgb[i + 1] = Math.round((0.5 * v2 + 0.5 * v3) * 240);
        rgb[i + 2] = Math.round((0.5 * (1 - v1) + 0.5 * v2) * 240);
      }
    }
    return rgb;
  };

  const rgb0 = renderPlane(cam0);
  const rgb1 = renderPlane(cam1);
  const px = estimateParallaxDepth(rgb0, rgb1, cam0, cam1, W, H, { near: 0.6, far: 4.0, planes: 40, stride: 4 });
  assert.ok(px, "must triangulate parallax anchors when camera moves 16 cm");
  assert.ok(px.anchorCount >= 25, `expected >= 25 anchors, got ${px.anchorCount}`);

  // Verify median triangulated depth against true plane distance (~1.80 m)
  const zs = [];
  for (let i = 0; i < W * H; i++) if (px.anchors[i] > 0) zs.push(px.anchors[i]);
  zs.sort((a, b) => a - b);
  const medZ = zs[zs.length >> 1];
  assert.ok(Math.abs(medZ - 1.80) < 0.12, `expected parallax median ~1.80m, got ${medZ.toFixed(3)}m`);
  void projectToCamera;
});

test("autoForegroundMask refines coarse YOLO masks and auto-segments unlabeled foreground objects + temporal hysteresis", () => {
  const W = 96, H = 96;
  const rgb = new Uint8Array(W * H * 3);
  const depth = new Float32Array(W * H);
  const gtMask = new Uint8Array(W * H);
  const coarseYolo = new Uint8Array(W * H);

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      const dx = x - 48, dy = y - 48;
      const inObj = dx * dx + dy * dy <= 22 * 22;
      gtMask[i] = inObj ? 255 : 0;
      depth[i] = inObj ? 1.15 : 3.4;
      const c = inObj ? [220, 120, 70] : [35, 45, 60];
      rgb[i * 3] = c[0]; rgb[i * 3 + 1] = c[1]; rgb[i * 3 + 2] = c[2];
      // Oversized coarse YOLO blob spilling 5 px into background wall
      coarseYolo[i] = dx * dx + dy * dy <= 27 * 27 ? 255 : 0;
    }
  }

  const iou = (a, b) => {
    let inter = 0, uni = 0;
    for (let i = 0; i < a.length; i++) {
      const fa = a[i] >= 128, fb = b[i] >= 128;
      if (fa && fb) inter++;
      if (fa || fb) uni++;
    }
    return uni ? inter / uni : 0;
  };

  // A) Refining coarse YOLO mask removes background halo fringe
  const refinedYolo = autoForegroundMask(rgb, depth, W, H, coarseYolo, { mode: "auto" });
  assert.ok(refinedYolo);
  const iouCoarse = iou(coarseYolo, gtMask);
  const iouRefined = iou(refinedYolo, gtMask);
  assert.ok(iouRefined > iouCoarse + 0.15, `guided YOLO refine must improve IoU: coarse=${iouCoarse.toFixed(3)} refined=${iouRefined.toFixed(3)}`);
  assert.ok(iouRefined > 0.9, `expected refined IoU > 0.90, got ${iouRefined.toFixed(3)}`);

  // B) Auto-masking an unlabeled object WITHOUT YOLO using depth + border flood-fill
  const autoObj = autoForegroundMask(rgb, depth, W, H, null, { mode: "auto" });
  assert.ok(autoObj, "must automatically extract foreground object when no YOLO mask provided");
  const iouAuto = iou(autoObj, gtMask);
  assert.ok(iouAuto > 0.9, `expected depth-salience object IoU > 0.90, got ${iouAuto.toFixed(3)}`);

  // C) TemporalMaskStabilizer holds across a brief 1-frame dropout without blinking off
  const stab = new TemporalMaskStabilizer(0.6, 0.35, 0.55);
  const m0 = stab.apply(gtMask);
  const m1 = stab.apply(gtMask);
  const empty = new Uint8Array(W * H);
  const mDrop = stab.apply(empty); // prob drops from 1.0 -> 0.40 >= loThreshold (0.35) -> holds cleanly!
  assert.ok(iou(m0, gtMask) > 0.99 && iou(m1, gtMask) > 0.99);
  assert.ok(iou(mDrop, gtMask) > 0.99, "single-frame mask dropout must be stabilized without flicker");
});
