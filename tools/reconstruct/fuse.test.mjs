import { test } from 'node:test';
import assert from 'node:assert/strict';
import { occlusionCapture, syntheticCapture } from './fixture.mjs';
import { reconstruct, sweepDepths } from './surface.mjs';
import { runExperiment } from './experiment.mjs';
import { Demuxer, GeometryProfile } from '@ares/core';

const fused = { mode: 'fused', near: 1.2, far: 3, maxReferences: 5, supportLimit: 4, step: 2, minComponent: 8, voxel: 0.04, texel: 0.01 };

test('fused reconstruction writes one mesh frame with one atlas and covers the occlusion fixture', async () => {
  const { views } = occlusionCapture();
  const r = await runExperiment(views, fused);
  const file = Demuxer.parse(r.bytes);
  assert.equal(file.header.geometryProfile, GeometryProfile.MeshIPB);
  assert.equal(file.header.frameCount, 1);
  assert.equal(r.report.method, 'fused-surface-atlas-v1');
  assert.equal(r.result.stats.keptComponents, 2, 'foreground rectangle and background stay separate surfaces');
  const m = r.report.heldOut[0].decodedAres;
  assert.ok(m.coverage > 0.75, `coverage ${m.coverage}`);
  assert.ok(m.coveredPsnrDb > 33, `covered PSNR ${m.coveredPsnrDb}`);
});

test('fused reconstruction ignores held-out pixels', async () => {
  const { views } = occlusionCapture();
  const poisoned = views.map(v => v.split === 'test' ? { ...v, rgb: new Uint8Array(v.rgb.length).fill(17) } : v);
  const a = await runExperiment(views, fused), b = await runExperiment(poisoned, fused);
  assert.deepEqual(a.result.frame, b.result.frame);
  assert.deepEqual(a.result.atlas.rgb, b.result.atlas.rgb);
});

test('zncc cost is invariant to a gain and offset applied to one support view', () => {
  const { views } = syntheticCapture();
  const train = views.filter(v => v.split === 'train');
  const ref = train[0], support = train.slice(1);
  const xs = [], ys = [];
  for (let x = 4; x < ref.width - 4; x += 4) xs.push(x);
  for (let y = 4; y < ref.height - 4; y += 4) ys.push(y);
  const o = { near: 1, far: 4, planes: 64, patch: 2, minVariance: 0.00002, cost: 'zncc', bestSupport: 0, uniqueness: 1, subpixel: true };
  const a = sweepDepths(ref, support, xs, ys, o);
  const dimmed = { ...support[0], rgb: support[0].rgb.map(c => Math.round(c * 0.7 + 20)) };
  const b = sweepDepths(ref, [dimmed, ...support.slice(1)], xs, ys, o);
  let same = 0, both = 0;
  for (let i = 0; i < a.depth.length; i++) if (a.depth[i] > 0 && b.depth[i] > 0) { both++; if (Math.abs(a.depth[i] - b.depth[i]) < 0.02 * a.depth[i]) same++; }
  assert.ok(both > 50 && same / both > 0.95, `${same} of ${both} depths unchanged`);
  // The SSD cost has no such invariance: the reconstruction still runs and reports its own result.
  assert.ok(reconstruct(views, { cost: 'ssd' }).stats.accepted > 0);
});

test('coarse-to-fine depth sweep matches exact sweep closely and records worldUp in fused output', async () => {
  const { views } = syntheticCapture();
  const train = views.filter(v => v.split === 'train');
  const ref = train[0], support = train.slice(1);
  const xs = [], ys = [];
  for (let x = 4; x < ref.width - 4; x += 4) xs.push(x);
  for (let y = 4; y < ref.height - 4; y += 4) ys.push(y);
  const base = { near: 1, far: 4, planes: 64, patch: 2, minVariance: 0.00002, cost: 'zncc', bestSupport: 0, uniqueness: 1, subpixel: true };
  const exact = sweepDepths(ref, support, xs, ys, { ...base, coarseStride: 1 });
  const fast = sweepDepths(ref, support, xs, ys, { ...base, coarseStride: 4 });
  let agreed = 0, compared = 0;
  for (let i = 0; i < exact.depth.length; i++) {
    if (exact.depth[i] > 0 && fast.depth[i] > 0) {
      compared++;
      if (Math.abs(exact.depth[i] - fast.depth[i]) < 0.02 * exact.depth[i]) agreed++;
    }
  }
  assert.ok(compared > 50 && agreed / compared > 0.92, `coarse-to-fine agreement ${agreed}/${compared}`);

  const occ = await runExperiment(occlusionCapture().views, fused);
  const file = Demuxer.parse(occ.bytes);
  assert.ok(Array.isArray(occ.result.stats.worldUp) && occ.result.stats.worldUp.length === 3);
  assert.ok(typeof file.superblock.meta['world.up'] === 'string');
});
