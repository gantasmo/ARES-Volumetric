import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises";
import { EventEmitter } from "node:events";
import { Readable } from "node:stream";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  BlockType,
  Demuxer,
  decodeGeometryBlock,
  decodePFrameBlock,
  meshoptReady,
  reliefFromMeta,
} from "@ares/core";
import {
  CausalDepthStabilizer,
  ClockSync,
  LiveVolumetricEncoder,
  buildVolumetricCaptureFrame,
  camToWorld,
  encodeTextureVideo,
  ffmpegAvailable,
  fuseHybridDepth,
  packAtlasFrame,
  proceduralAtlas,
  projectToCamera,
  questSensorIntrinsics,
  solvePhonePoseFromScreenTag,
  unityPoseToAresCamera,
  unprojectFromCamera,
} from "../dist/index.js";
import { bakeGeometryFrames } from "../../../tools/studio-upgrade.mjs";
import { createCaptureBridge, packLiveFrameEnvelope } from "../../../tools/capture-bridge.mjs";

const near = (got, want, tol, label) =>
  assert.ok(Math.abs(got - want) <= tol, `${label}: got ${got}, want ${want} +- ${tol}`);

function lookAtCameraPose(eye, target, up = [0, 1, 0]) {
  const fz = [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]];
  const fl = Math.hypot(fz[0], fz[1], fz[2]);
  const z = [fz[0] / fl, fz[1] / fl, fz[2] / fl]; // OpenCV +Z forward
  // OpenCV +X right = z x up
  const rx = [z[1] * up[2] - z[2] * up[1], z[2] * up[0] - z[0] * up[2], z[0] * up[1] - z[1] * up[0]];
  const rl = Math.hypot(rx[0], rx[1], rx[2]);
  const x = [rx[0] / rl, rx[1] / rl, rx[2] / rl];
  // OpenCV +Y down = z x x
  const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
  return {
    R_c2w: [x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]],
    position: eye,
  };
}

/** Ray-sphere intersection for synthetic volumetric performer captures. */
function renderSphereView(cam, sphereCenter, radius, opts = {}) {
  const W = cam.intrinsics.width, H = cam.intrinsics.height;
  const { fx, fy, cx, cy } = cam.intrinsics;
  const metricU16 = new Uint16Array(W * H);
  const neuralU8 = new Uint8Array(W * H);
  const mask = new Uint8Array(W * H);
  const rgb = new Uint8Array(W * H * 3);
  const bg = opts.bgColor ?? [20, 24, 30];
  const tint = opts.tint ?? [220, 140, 90];

  const o = cam.pose.position;
  const zNear = 0.6, zFar = 3.5;
  const invNear = 1 / zNear, invFar = 1 / zFar;

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      const pCam = [(x + 0.5 - cx) / fx, (y + 0.5 - cy) / fy, 1];
      const pW = camToWorld(cam.pose, pCam);
      const dx = pW[0] - o[0], dy = pW[1] - o[1], dz = pW[2] - o[2];
      const dLen = Math.hypot(dx, dy, dz);
      const ux = dx / dLen, uy = dy / dLen, uz = dz / dLen;

      const ocx = o[0] - sphereCenter[0], ocy = o[1] - sphereCenter[1], ocz = o[2] - sphereCenter[2];
      const b = ocx * ux + ocy * uy + ocz * uz;
      const c = ocx * ocx + ocy * ocy + ocz * ocz - radius * radius;
      const disc = b * b - c;

      if (disc > 0) {
        const t = -b - Math.sqrt(disc);
        if (t > 0.2) {
          const hit = [o[0] + ux * t, o[1] + uy * t, o[2] + uz * t];
          // Camera-space Z along optical axis
          const proj = projectToCamera(cam, hit);
          if (proj && proj[2] > 0.2) {
            const z = proj[2];
            mask[i] = 255;
            // Optional quantization/noise on metric sensor depth
            const noisyZ = z + (opts.metricNoise ? Math.sin(x * 0.7 + y * 1.1) * opts.metricNoise : 0);
            metricU16[i] = Math.min(65535, Math.max(1, Math.round(noisyZ * 1000)));
            // Crisp relative disparity in [0..255]
            const disp = Math.max(0, Math.min(1, (1 / z - invFar) / (invNear - invFar)));
            neuralU8[i] = Math.round(disp * 255);
            const shade = 0.5 + 0.5 * ((hit[1] - sphereCenter[1]) / radius);
            rgb[i * 3] = Math.round(tint[0] * shade);
            rgb[i * 3 + 1] = Math.round(tint[1] * shade);
            rgb[i * 3 + 2] = Math.round(tint[2] * shade);
            continue;
          }
        }
      }
      rgb[i * 3] = bg[0];
      rgb[i * 3 + 1] = bg[1];
      rgb[i * 3 + 2] = bg[2];
    }
  }
  return { rgb, metricU16, neuralU8, mask };
}

/* ------------------------------------------------------------------------------------------------ */
/* 1. Calibration & Clock Sync                                                                       */

test("unityPoseToAresCamera converts left-handed Unity pose into det=+1 ARES OpenCV camera pose", () => {
  // Identity Unity pose at (0, 1.6, 2.0) looking down Unity +Z -> ARES (0, 1.6, -2.0) looking down -Z.
  const id = unityPoseToAresCamera([0, 1.6, 2.0], [0, 0, 0, 1]);
  assert.deepEqual(id.position, [0, 1.6, -2.0]);
  const R = id.R_c2w;
  const det =
    R[0] * (R[4] * R[8] - R[5] * R[7]) -
    R[1] * (R[3] * R[8] - R[5] * R[6]) +
    R[2] * (R[3] * R[7] - R[4] * R[6]);
  near(det, 1, 1e-6, "det(R_c2w)");
  // Point 1m in front of camera in OpenCV (0, 0, 1) -> ARES (0, 1.6, -3.0).
  const front = camToWorld(id, [0, 0, 1]);
  near(front[0], 0, 1e-6, "front.x");
  near(front[1], 1.6, 1e-6, "front.y");
  near(front[2], -3.0, 1e-6, "front.z");
  // Point 1m down in image (+Y OpenCV) -> ARES -Y (0, 0.6, -2.0).
  const down = camToWorld(id, [0, 1, 0]);
  near(down[1], 0.6, 1e-6, "down.y");
});

test("questSensorIntrinsics matches full sensor and MRUK crop rule", () => {
  const full = questSensorIntrinsics(1728, 1728);
  near(full.fx, 1168.3, 1e-3, "full fx");
  near(full.cx, 870.95, 1e-3, "full cx");
  const half = questSensorIntrinsics(864, 864);
  near(half.fx, 1168.3 / 2, 1e-3, "half fx");
  const rect = questSensorIntrinsics(640, 480);
  near(rect.fx, rect.fy, 1e-6, "square pixels on 4:3 crop");
  near(rect.cx, (870.95 * 640) / 1728, 1e-2, "crop cx");
});

test("solvePhonePoseFromScreenTag recovers exact 6-DoF phone pose for rear and front cameras", () => {
  // Ground-truth phone pose tilted 35 deg around Y at (1.2, 1.1, -0.8)
  const gt = lookAtCameraPose([1.2, 1.1, -0.8], [0, 1.0, -2.0]);
  const tagW = 0.068, tagH = 0.145; // Galaxy S26 Ultra active screen area (metres)
  const lensOffset = [0.018, -0.055, 0.008];
  // Construct 4 observed 3D screen corners in ARES world around tag centre
  const sx = [gt.R_c2w[0], gt.R_c2w[3], gt.R_c2w[6]];
  const sy = [gt.R_c2w[1], gt.R_c2w[4], gt.R_c2w[7]];
  const sz = [gt.R_c2w[2], gt.R_c2w[5], gt.R_c2w[8]];
  const tagCentre = [
    gt.position[0] - sx[0] * lensOffset[0] - sy[0] * lensOffset[1] - sz[0] * lensOffset[2],
    gt.position[1] - sx[1] * lensOffset[0] - sy[1] * lensOffset[1] - sz[1] * lensOffset[2],
    gt.position[2] - sx[2] * lensOffset[0] - sy[2] * lensOffset[1] - sz[2] * lensOffset[2],
  ];
  const corner = (u, v) => [
    tagCentre[0] + sx[0] * u + sy[0] * v,
    tagCentre[1] + sx[1] * u + sy[1] * v,
    tagCentre[2] + sx[2] * u + sy[2] * v,
  ];
  const solved = solvePhonePoseFromScreenTag({
    topLeft: corner(-tagW / 2, -tagH / 2),
    topRight: corner(tagW / 2, -tagH / 2),
    bottomRight: corner(tagW / 2, tagH / 2),
    bottomLeft: corner(-tagW / 2, tagH / 2),
    lensOffsetMeters: lensOffset,
  });
  near(solved.observedSizeMeters[0], tagW, 1e-6, "tag width");
  near(solved.observedSizeMeters[1], tagH, 1e-6, "tag height");
  near(solved.rmsErrorMeters, 0, 1e-6, "tag rms");
  for (let i = 0; i < 3; i++) near(solved.pose.position[i], gt.position[i], 1e-6, `pos[${i}]`);
  for (let i = 0; i < 9; i++) near(solved.pose.R_c2w[i], gt.R_c2w[i], 1e-6, `R[${i}]`);

  // Round-trip projection / unprojection with solved pose
  const cam = { id: "s26", intrinsics: { width: 640, height: 480, fx: 520, fy: 520, cx: 320, cy: 240 }, pose: solved.pose };
  const target = [0.1, 1.05, -1.9];
  const uvz = projectToCamera(cam, target);
  assert.ok(uvz);
  const back = unprojectFromCamera(cam, uvz[0], uvz[1], uvz[2]);
  for (let i = 0; i < 3; i++) near(back[i], target[i], 1e-5, `unproject[${i}]`);

  // Front-facing selfie camera flips Z and X (still det = +1)
  const front = solvePhonePoseFromScreenTag({
    topLeft: corner(-tagW / 2, -tagH / 2),
    topRight: corner(tagW / 2, -tagH / 2),
    bottomRight: corner(tagW / 2, tagH / 2),
    bottomLeft: corner(-tagW / 2, tagH / 2),
    cameraFacesScreen: true,
  });
  near(front.pose.R_c2w[2], -gt.R_c2w[2], 1e-6, "front looks opposite rear");
});

test("ClockSync rejects high-RTT Wi-Fi spikes and recovers true phone-to-Quest offset", () => {
  const sync = new ClockSync(16);
  const trueOffset = 4250.0; // phone clock is +4250ms ahead of Quest
  // Clean low-RTT exchanges (4..6ms RTT)
  for (let i = 0; i < 6; i++) {
    const t0 = 1000 + i * 100;
    const rtt = 4 + (i % 3);
    sync.record(t0, t0 + rtt * 0.5 + trueOffset, t0 + rtt);
  }
  // Asymmetric Wi-Fi jitter spikes (80ms delay on return path -> biased by -35ms)
  sync.record(2000, 2005 + trueOffset, 2085);
  sync.record(2100, 2105 + trueOffset, 2220);

  near(sync.offsetMs, trueOffset, 0.5, "clock offset");
  near(sync.minRttMs, 4, 1e-6, "min rtt");
  near(sync.phoneToQuestMs(10000 + trueOffset), 10000, 0.5, "phoneToQuestMs");
});

/* ------------------------------------------------------------------------------------------------ */
/* 2. Hybrid Metric Depth Fusion & Causal Stabilizer                                                 */

test("fuseHybridDepth locks crisp uint8 neural disparity onto noisy uint16 metric sensor depth", () => {
  const cam = {
    id: "quest",
    intrinsics: { width: 96, height: 96, fx: 90, fy: 90, cx: 48, cy: 48 },
    pose: lookAtCameraPose([0, 1.0, 0], [0, 1.0, -1.8]),
  };
  const { metricU16, neuralU8, mask } = renderSphereView(cam, [0, 1.0, -1.8], 0.42, { metricNoise: 0.015 });
  const clean = renderSphereView(cam, [0, 1.0, -1.8], 0.42, { metricNoise: 0 });
  const fused = fuseHybridDepth(metricU16, neuralU8, 96, 96, mask, { near: 0.25, far: 4.5 });

  assert.equal(fused.fused, true);
  assert.ok(fused.medresTiled < 0.02, `expected tight tiled fit residual, got ${fused.medresTiled}`);

  // Compare fused metric depth against clean ground truth on foreground pixels
  let errSum = 0, cnt = 0;
  for (let i = 0; i < 96 * 96; i++) {
    if (!mask[i]) {
      assert.equal(fused.depth[i], 0, "background must remain masked out");
      continue;
    }
    const gtZ = clean.metricU16[i] / 1000;
    errSum += Math.abs(fused.depth[i] - gtZ);
    cnt++;
  }
  assert.ok(cnt > 500);
  assert.ok(errSum / cnt < 0.015, `mean depth error ${errSum / cnt} m too high`);
});

test("CausalDepthStabilizer smooths jitter and snaps immediately across motion jumps", () => {
  const stab = new CausalDepthStabilizer(0.4, 0.06);
  const f0 = stab.apply(new Float32Array([1.80, 1.80, 0]));
  near(f0[0], 1.80, 1e-6, "frame 0 passthrough");
  // Small sensor jitter (+2cm = 1.1% < 6%) -> smoothed by alpha=0.4
  const f1 = stab.apply(new Float32Array([1.82, 1.20, 1.50]));
  near(f1[0], 0.4 * 1.82 + 0.6 * 1.80, 1e-5, "jitter smoothed");
  // Large motion jump (1.80 -> 1.20 = 50% > 6%) -> snaps immediately to 1.20
  near(f1[1], 1.20, 1e-5, "motion jump snapped");
  // Newly visible foreground pixel (0 -> 1.50) -> snaps immediately
  near(f1[2], 1.50, 1e-5, "newly visible snapped");
});

/* ------------------------------------------------------------------------------------------------ */
/* 3. Parallel Texture Video Encoding                                                                */

test("encodeTextureVideo encodes multiple GOPs concurrently with valid keyframes", async (t) => {
  if (!(await ffmpegAvailable())) return t.skip("ffmpeg unavailable");
  const work = await mkdtemp(join(tmpdir(), "ares-par-tex-"));
  try {
    const png = proceduralAtlas(64).png;
    for (let i = 1; i <= 6; i++) {
      await writeFile(join(work, `atlas-${String(i).padStart(4, "0")}.png`), png);
    }
    const tv = await encodeTextureVideo({
      dir: work,
      pattern: "atlas-%04d.png",
      startNumber: 1,
      frameCount: 6,
      gopLength: 3,
      fps: 30,
      codec: "vp9",
      size: 64,
      crf: 34,
      concurrency: 2,
    });
    assert.equal(tv.gops.length, 2);
    assert.equal(tv.gops[0].frames.length, 3);
    assert.equal(tv.gops[1].frames.length, 3);
    assert.equal(tv.gops[0].frames[0].isKey, true);
    assert.equal(tv.gops[1].frames[0].isKey, true);
  } finally {
    await rm(work, { recursive: true, force: true });
  }
});

/* ------------------------------------------------------------------------------------------------ */
/* 4. Single-View Live Masked Volumetric Video (Sheets I+P + Relief Metadata)                        */

test("LiveVolumetricEncoder single-view masked sheets produces temporal I+P .ares with relief metadata", async () => {
  await meshoptReady();
  const hasFf = await ffmpegAvailable();
  const work = await mkdtemp(join(tmpdir(), "ares-live-sheet-"));
  try {
    const out = join(work, "single-live.ares");
    const cam = {
      id: "quest-left",
      intrinsics: { width: 64, height: 64, fx: 60, fy: 60, cx: 32, cy: 32 },
      pose: lookAtCameraPose([0, 1.2, 0], [0, 1.2, -1.8]),
    };
    const enc = await LiveVolumetricEncoder.open({
      out,
      fps: 30,
      gopLength: 6,
      texSize: 128,
      codec: "vp9",
      noTexture: !hasFf,
      gridW: 32,
      gridH: 32,
      near: 0.3,
      far: 4.0,
      sheets: true,
    });

    for (let f = 0; f < 6; f++) {
      const center = [Math.sin(f * 0.25) * 0.08, 1.2, -1.75 + f * 0.03];
      const v = renderSphereView(cam, center, 0.38);
      const r = await enc.pushFrame({
        timestampMs: f * 33.33,
        primary: { camera: cam, rgb: v.rgb, metricDepth: v.metricU16, neuralDepth: v.neuralU8, mask: v.mask },
      });
      assert.equal(r.frameIndex, f);
      assert.equal(r.primaryFused, true);
    }
    const res = await enc.finish();
    assert.equal(res.frames, 6);
    assert.equal(res.temporalFrames, 6, "fixed-topology masked sheets must code via I+P temporal path");
    assert.equal(res.intraFrames, 0);

    const parsed = Demuxer.parse(new Uint8Array(await readFile(out)));
    assert.equal(parsed.header.frameCount, 6);
    const relief = reliefFromMeta(parsed.superblock.meta);
    assert.ok(relief, "single-view stationary sheets must emit valid relief.* metadata");
    assert.ok(relief.slope > 0 && relief.depthMax > 0);
    if (hasFf) {
      const vid = Demuxer.textureVideo(parsed);
      assert.equal(vid?.fourcc, "VP09");
      const chunk = Demuxer.chunkAt(parsed, parsed.gopIndex[0]);
      assert.equal(Demuxer.textureFrames(parsed, chunk, 0).length, 6);
    }

    // Decode all 6 geometry frames (I + 5 P-frames) via core decoder
    const chunk = Demuxer.chunkAt(parsed, parsed.gopIndex[0]);
    const blocks = Demuxer.geometryBlocks(parsed, chunk);
    assert.equal(blocks.length, 6);
    assert.equal(blocks[0].type, BlockType.GeometryI);
    let state = decodeGeometryBlock(blocks[0].data);
    for (let i = 1; i < 6; i++) {
      assert.equal(blocks[i].type, BlockType.GeometryPB);
      const p = decodePFrameBlock(blocks[i].data, state.positionsQ);
      state = { ...state, positionsQ: p.positionsQ };
    }
    assert.equal(state.vertexCount, 32 * 32);

    // A wider file box must not change the local GOP coordinates used by Bake.
    const wide = { ...parsed, superblock: { ...parsed.superblock,
      aabb: { min: [-50, -50, -50], max: [50, 50, 50] } } };
    const baked = [...bakeGeometryFrames(wide)];
    assert.equal(baked.length, 6);
    assert.deepEqual(baked[0].bmin, chunk.gopAabb.min);
    const levels = 2 ** parsed.superblock.quantBitsPos - 1;
    assert.deepEqual(baked[0].scale, chunk.gopAabb.max.map((x, i) => (x - chunk.gopAabb.min[i]) / levels));
    assert.deepEqual(baked[5].geom.positionsQ, state.positionsQ);
    assert.deepEqual(baked[5].geom.indices, state.indices);
    assert.deepEqual(baked[5].geom.uvsQ, state.uvsQ);
  } finally {
    await rm(work, { recursive: true, force: true });
  }
});

/* ------------------------------------------------------------------------------------------------ */
/* 5. Dual-View Volumetric Video (Quest 3 + S26 Ultra Hero + Cross-View Metric Anchoring + Assist)   */

test("LiveVolumetricEncoder dual-view fuses Quest + S26 Ultra (neural-only) with wrap-around & assist sidecar", async () => {
  await meshoptReady();
  const hasFf = await ffmpegAvailable();
  const work = await mkdtemp(join(tmpdir(), "ares-live-dual-"));
  const assistDir = join(work, "take.assist");
  try {
    const out = join(work, "dual-live.ares");
    const subjectCenter = [0, 1.0, -1.8];
    const questCam = {
      id: "quest-left",
      intrinsics: { width: 80, height: 80, fx: 76, fy: 76, cx: 40, cy: 40 },
      pose: lookAtCameraPose([0, 1.0, 0], subjectCenter),
    };
    // S26 Ultra placed ~65 deg off to the performer's right side for true 3D wrap-around & hero texture!
    const s26Cam = {
      id: "s26-hero",
      intrinsics: { width: 80, height: 80, fx: 84, fy: 84, cx: 40, cy: 40 },
      pose: lookAtCameraPose([1.45, 1.0, -1.15], subjectCenter),
    };

    // Quick sanity check on packAtlasFrame stacked layout
    const probeQ = renderSphereView(questCam, subjectCenter, 0.4, { tint: [240, 40, 40] });
    const probeH = renderSphereView(s26Cam, subjectCenter, 0.4, { tint: [40, 240, 40] });
    const stacked = packAtlasFrame(probeQ.rgb, 80, 80, 128, { rgb: probeH.rgb, width: 80, height: 80 });
    assert.equal(stacked.byteLength, 128 * 128 * 3);

    // Check dual-view assembly directly for both UV bands & 3D wrap-around
    const assembled = buildVolumetricCaptureFrame(
      { camera: questCam, rgb: probeQ.rgb, metricDepth: probeQ.metricU16, neuralDepth: probeQ.neuralU8, mask: probeQ.mask },
      // Notice: hero provides ONLY neuralDepth (u8 ZipDepth) + mask — NO metricDepth!
      { camera: s26Cam, rgb: probeH.rgb, neuralDepth: probeH.neuralU8, mask: probeH.mask },
      { gridW: 36, gridH: 36, near: 0.25, far: 4.5, texSize: 128, heroPriority: "best-angle" },
    );
    assert.equal(assembled.primaryFused, true);
    assert.equal(assembled.heroFused, true, "hero neural depth must cross-calibrate onto Quest projected metric anchors");
    assert.ok(assembled.primaryTriangles > 100, `expected primary triangles, got ${assembled.primaryTriangles}`);
    assert.ok(assembled.heroTriangles > 100, `expected hero wrap-around/best-angle triangles, got ${assembled.heroTriangles}`);

    // Verify UVs populate BOTH top half [0, 0.5] (Quest) and bottom half [0.5, 1.0] (S26 Ultra)
    let topUvs = 0, botUvs = 0;
    for (let i = 1; i < assembled.mesh.uvs.length; i += 2) {
      if (assembled.mesh.uvs[i] < 0.5) topUvs++;
      else botUvs++;
    }
    assert.ok(topUvs > 50 && botUvs > 50, `expected UVs in both atlas bands, got top=${topUvs}, bot=${botUvs}`);

    // Run full 4-frame live encode with capture-assist sidecar
    const enc = await LiveVolumetricEncoder.open({
      out,
      fps: 30,
      gopLength: 4,
      texSize: 128,
      codec: "vp9",
      noTexture: !hasFf,
      gridW: 36,
      gridH: 36,
      near: 0.25,
      far: 4.5,
      assistDir,
      saveAssistRgb: true,
    });
    for (let f = 0; f < 4; f++) {
      const c = [Math.sin(f * 0.3) * 0.05, 1.0, -1.8 + f * 0.02];
      const qv = renderSphereView(questCam, c, 0.4, { tint: [220, 120, 80] });
      const hv = renderSphereView(s26Cam, c, 0.4, { tint: [80, 180, 240] });
      await enc.pushFrame({
        timestampMs: f * 33.33,
        primary: { camera: questCam, rgb: qv.rgb, metricDepth: qv.metricU16, neuralDepth: qv.neuralU8, mask: qv.mask },
        hero: { camera: s26Cam, rgb: hv.rgb, neuralDepth: hv.neuralU8, mask: hv.mask },
      });
    }
    const res = await enc.finish();
    assert.equal(res.frames, 4);
    assert.equal(res.dualViewFrames, 4);
    assert.equal(res.fusedPrimaryFrames, 4);
    assert.equal(res.fusedHeroFrames, 4);
    assert.ok(res.assistManifest);

    // Verify playable .ares output
    const parsed = Demuxer.parse(new Uint8Array(await readFile(out)));
    assert.equal(parsed.header.frameCount, 4);
    assert.equal(parsed.superblock.meta["capture.mode"], "dual-view-live");
    assert.equal(reliefFromMeta(parsed.superblock.meta), null, "dual-view clip must NOT emit single-camera relief discard");

    // Verify capture-assist manifest and binary sidecars
    const manifest = JSON.parse(await readFile(res.assistManifest, "utf8"));
    assert.equal(manifest.schema, "ares.capture-assist.v1");
    assert.equal(manifest.frameCount, 4);
    assert.equal(manifest.dualViewFrames, 4);
    assert.equal(manifest.frames.length, 4);
    assert.ok(manifest.frames[0].hero.rgbFile);
    await stat(join(assistDir, manifest.frames[0].primary.depthFile));
    await stat(join(assistDir, manifest.frames[0].hero.depthFile));
    await stat(join(assistDir, manifest.frames[0].hero.rgbFile));
  } finally {
    await rm(work, { recursive: true, force: true });
  }
});

/* ------------------------------------------------------------------------------------------------ */
/* 6. Live Capture HTTP Bridge End-to-End                                                            */

/** Invoke `bridge.handle(req, res)` directly over in-memory streams (works in sandbox without TCP). */
function dispatch(bridge, method, path, { headers = {}, body = null } = {}) {
  return new Promise((resolve, reject) => {
    const req = new Readable({ read() {} });
    req.method = method;
    req.url = path;
    req.headers = Object.fromEntries(Object.entries(headers).map(([k, v]) => [k.toLowerCase(), v]));
    const chunks = [];
    const res = new EventEmitter();
    res.statusCode = 200;
    res.headers = {};
    res.writeHead = (status, hdrs = {}) => {
      res.statusCode = status;
      for (const [k, v] of Object.entries(hdrs)) res.headers[k.toLowerCase()] = String(v);
      return res;
    };
    res.write = (chunk) => {
      chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
      return true;
    };
    res.end = (chunk) => {
      if (chunk) chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
      const buf = Buffer.concat(chunks);
      res.emit("finish");
      resolve({
        status: res.statusCode,
        headers: res.headers,
        buffer: buf,
        json: () => JSON.parse(buf.toString("utf8")),
      });
    };
    Promise.resolve(bridge.handle(req, res)).catch(reject);
    if (body != null) {
      req.push(Buffer.isBuffer(body) ? body : Buffer.from(typeof body === "string" ? body : JSON.stringify(body)));
    }
    req.push(null);
  });
}

test("capture-bridge HTTP server ingests binary Quest+S26 frames, calibrates tag, and serves 206 Range .ares", async () => {
  await meshoptReady();
  const hasFf = await ffmpegAvailable();
  const work = await mkdtemp(join(tmpdir(), "ares-bridge-"));
  const bridge = createCaptureBridge({ outDir: work });

  try {
    // 1. Calibrate S26 Ultra hero camera from 4 observed 3D screen-tag corners
    const subjectCenter = [0, 1.0, -1.8];
    const gtHeroPose = lookAtCameraPose([1.3, 1.0, -1.1], subjectCenter);
    const sx = [gtHeroPose.R_c2w[0], gtHeroPose.R_c2w[3], gtHeroPose.R_c2w[6]];
    const sy = [gtHeroPose.R_c2w[1], gtHeroPose.R_c2w[4], gtHeroPose.R_c2w[7]];
    const p = gtHeroPose.position;
    const hw = 0.035, hh = 0.07;
    const mkCorner = (u, v) => [p[0] + sx[0] * u + sy[0] * v, p[1] + sx[1] * u + sy[1] * v, p[2] + sx[2] * u + sy[2] * v];

    const calRes = (await dispatch(bridge, "POST", "/live/calibrate-tag", {
      headers: { "Content-Type": "application/json" },
      body: {
        topLeft: mkCorner(-hw, -hh),
        topRight: mkCorner(hw, -hh),
        bottomRight: mkCorner(hw, hh),
        bottomLeft: mkCorner(-hw, hh),
        intrinsics: { width: 64, height: 64, fx: 68, fy: 68, cx: 32, cy: 32 },
      },
    })).json();
    assert.equal(calRes.ok, true);
    assert.ok(calRes.calibratedHero.rmsErrorMeters < 1e-5);

    // 2. Record nLode clock sync sample
    const clkRes = (await dispatch(bridge, "POST", "/live/clock-sample", {
      headers: { "Content-Type": "application/json" },
      body: { tSendMs: 1000, tPhoneMs: 6002, tRecvMs: 1004 },
    })).json();
    assert.equal(clkRes.ok, true);
    near(clkRes.offsetMs, 5000, 0.1, "bridge clock sync");

    // 3. Start capture session
    const startRes = (await dispatch(bridge, "POST", "/live/start", {
      headers: { "Content-Type": "application/json" },
      body: {
        name: "quest-s26-take1",
        fps: 30,
        gopLength: 4,
        texSize: 128,
        noTexture: !hasFf,
        gridW: 28,
        gridH: 28,
        assist: true,
      },
    })).json();
    assert.equal(startRes.ok, true);

    // 4. Push 4 binary-envelope dual-view frames (Quest uses raw Unity pose; S26 uses calibrated tag pose!)
    const questCam = {
      id: "quest-left",
      intrinsics: { width: 64, height: 64, fx: 60, fy: 60, cx: 32, cy: 32 },
      pose: unityPoseToAresCamera([0, 1.0, 0], [0, 0, 0, 1]),
    };
    const s26Cam = {
      id: "s26-hero",
      intrinsics: { width: 64, height: 64, fx: 68, fy: 68, cx: 32, cy: 32 },
      pose: gtHeroPose,
    };

    for (let f = 0; f < 4; f++) {
      const c = [0, 1.0, -1.8 + f * 0.02];
      const qv = renderSphereView(questCam, c, 0.38);
      const hv = renderSphereView(s26Cam, c, 0.38);
      const qDepthBytes = new Uint8Array(qv.metricU16.buffer, qv.metricU16.byteOffset, qv.metricU16.byteLength);
      const env = packLiveFrameEnvelope(
        {
          timestampMs: f * 33.33,
          primary: {
            id: "quest-left",
            intrinsics: questCam.intrinsics,
            unityPose: { position: [0, 1.0, 0], quatXYZW: [0, 0, 0, 1] },
            rgbWidth: 64, rgbHeight: 64, rgbBytes: qv.rgb.byteLength,
            depthWidth: 64, depthHeight: 64,
            metricDepthFormat: "u16mm", metricDepthBytes: qDepthBytes.byteLength,
            neuralDepthFormat: "u8", neuralDepthBytes: qv.neuralU8.byteLength,
            maskWidth: 64, maskHeight: 64, maskBytes: qv.mask.byteLength,
          },
          hero: {
            id: "s26-hero",
            // Pose and intrinsics omitted -> inherited automatically from /live/calibrate-tag!
            rgbWidth: 64, rgbHeight: 64, rgbBytes: hv.rgb.byteLength,
            depthWidth: 64, depthHeight: 64,
            neuralDepthFormat: "u8", neuralDepthBytes: hv.neuralU8.byteLength,
            maskWidth: 64, maskHeight: 64, maskBytes: hv.mask.byteLength,
          },
        },
        [qv.rgb, qDepthBytes, qv.neuralU8, qv.mask, hv.rgb, hv.neuralU8, hv.mask],
      );
      const fr = (await dispatch(bridge, "POST", "/live/frame", {
        headers: { "Content-Type": "application/octet-stream" },
        body: env,
      })).json();
      assert.equal(fr.ok, true);
      assert.equal(fr.frameIndex, f);
      assert.equal(fr.primaryFused, true);
      assert.equal(fr.heroFused, true);
    }

    // 5. Status check before finish
    const st = (await dispatch(bridge, "GET", "/live/status")).json();
    assert.equal(st.active, true);
    assert.equal(st.frames, 4);

    // 6. Finish capture
    const fin = (await dispatch(bridge, "POST", "/live/finish")).json();
    assert.equal(fin.ok, true);
    assert.equal(fin.frames, 4);
    assert.equal(fin.dualViewFrames, 4);
    assert.equal(fin.latestUrl, "/live/latest.ares");
    assert.ok(fin.assistManifest);

    // 7. Verify HTTP 206 byte-range streaming on /live/latest.ares
    const headRange = await dispatch(bridge, "GET", "/live/latest.ares", { headers: { Range: "bytes=0-63" } });
    assert.equal(headRange.status, 206);
    assert.ok(headRange.headers["content-range"]?.startsWith("bytes 0-63/"));
    const first64 = new Uint8Array(headRange.buffer);
    assert.equal(first64.byteLength, 64);
    assert.equal(String.fromCharCode(...first64.subarray(0, 4)), "ARES");

    // 8. Fetch complete file and verify via Demuxer
    const fullResp = await dispatch(bridge, "GET", "/live/latest.ares");
    assert.equal(fullResp.status, 200);
    const parsed = Demuxer.parse(new Uint8Array(fullResp.buffer));
    assert.equal(parsed.header.frameCount, 4);
    if (hasFf) assert.equal(Demuxer.textureVideo(parsed)?.fourcc, "VP09");
  } finally {
    await bridge.close();
    await rm(work, { recursive: true, force: true });
  }
});
