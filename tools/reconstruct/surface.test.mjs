import { test } from 'node:test';
import assert from 'node:assert/strict';
import { syntheticCapture } from './fixture.mjs';
import { validateViews, reconstruct, project, unproject, imageMetrics } from './surface.mjs';
import { runExperiment, readOwnAtlas, rgbPng } from './experiment.mjs';
import { Demuxer, GeometryProfile } from '@ares/core';

test('rotated camera project/unproject and independently known translation agree',()=>{
  const v={fx:100,fy:120,cx:50,cy:40,R:[0,0,1,0,1,0,-1,0,0],t:[-3,2,1]};
  // World [0,0,4] maps to camera [1,2,1].
  assert.deepEqual(project(v,[0,0,4]),[150,280,1]);
  assert.deepEqual(unproject(v,150,280,1),[0,0,4]);
});

test('images alone recover synthetic curved-surface depths within search precision',()=>{
  const {views,truth}=syntheticCapture();
  const r=reconstruct(views), expected=truth.get(r.reference.id);
  let error=0,n=0;
  for (let y=0;y<r.ys.length;y++) for(let x=0;x<r.xs.length;x++) {
    const z=r.depths[y*r.xs.length+x];
    if (z) { error+=(z-expected[r.ys[y]*r.reference.width+r.xs[x]])**2; n++; }
  }
  const rmse=Math.sqrt(error/n);
  assert.ok(n/r.depths.length>0.5,'Must recover a substantial region');
  assert.ok(rmse<0.025,`depth RMSE ${rmse}`);
  // The left border can match only at incorrect depths where support enters
  // the image. Censored minima must not create a spurious wall there.
  assert.equal(r.depths[r.ys.indexOf(37)*r.xs.length+r.xs.indexOf(13)],0);
  assert.ok(r.frame.indices.length>0);
  assert.ok(r.frame.positions.every(Number.isFinite));
});

test('held-out pixels cannot influence reconstruction or atlas selection',()=>{
  const {views}=syntheticCapture(64,48);
  const a=reconstruct(views);
  const poisoned=views.map(v=>v.split==='test'?{...v,rgb:new Uint8Array(v.rgb.length).fill(255)}:v);
  const b=reconstruct(poisoned);
  assert.deepEqual(a.frame,b.frame);
  assert.deepEqual(a.depths,b.depths);
  assert.equal(a.reference.split,'train');
  assert.throws(()=>reconstruct(views,{reference:'held-out'}),/training view/);
});

test('no translation, invalid rotation, bad images, and textureless capture fail explicitly',()=>{
  const {views}=syntheticCapture(32,24);
  assert.throws(()=>validateViews(views.map((v,i)=>i? v:{...v,R:[-1,0,0,0,1,0,0,0,1]})),/proper rotation/);
  assert.throws(()=>validateViews(views.map((v,i)=>i? v:{...v,rgb:new Uint8Array(3)})),/byte count/);
  assert.throws(()=>reconstruct(views.map(v=>({...v,R:views[0].R,t:[0,0,0]}))),/translation/);
  assert.throws(()=>reconstruct(views.map((v,i)=>i===2?{...views[1],id:v.id}:v)),/translation/);
  assert.throws(()=>reconstruct(views.map(v=>({...v,rgb:new Uint8Array(v.rgb.length).fill(128)}))),/No supported surface/);
  assert.throws(()=>reconstruct(views,{near:3,far:2}),/near/);
  assert.throws(()=>reconstruct(views,{step:1000}),/Grid/);
});

test('actual ARES payload retains held-out quality and reports holes separately',async()=>{
  const {views}=syntheticCapture();
  const r=await runExperiment(views);
  const file=Demuxer.parse(r.bytes);
  assert.equal(file.header.geometryProfile,GeometryProfile.MeshIPB);
  assert.equal(file.header.frameCount,1);
  assert.ok(r.report.aresBytes<100_000);
  const m=r.report.heldOut[0];
  assert.ok(m.decodedAres.coverage>0.5);
  assert.ok(m.decodedAres.coveredPsnrDb>35);
  assert.ok(Math.abs(m.beforeEncoding.coveredPsnrDb-m.decodedAres.coveredPsnrDb)<0.5);
  assert.ok(m.decodedAres.fullFrameBlackBackgroundPsnrDb<m.decodedAres.coveredPsnrDb);
  assert.deepEqual(readOwnAtlas(Demuxer.textureAtlas(file).bytes).rgb,views[0].rgb);
});

test('PNG payload integrity and zero-coverage metrics cannot silently pass',()=>{
  const {views}=syntheticCapture(16,12), png=rgbPng(views[0]);
  const bad=png.slice(); bad[bad.length-5]^=1;
  assert.throws(()=>readOwnAtlas(bad),/CRC/);
  const render={rgb:new Uint8Array(views[0].rgb.length),depth:new Float32Array(16*12).fill(Infinity)};
  const m=imageMetrics(render,views[0]);
  assert.equal(m.coverage,0);
  assert.equal(m.coveredPsnrDb,null);
  assert.ok(Number.isFinite(m.fullFrameBlackBackgroundPsnrDb));
});

test('simplification makes a smaller shared surface with measurable quality',async()=>{
  const {views}=syntheticCapture(64,48);
  const a=await runExperiment(views,{step:2}),b=await runExperiment(views,{step:2,ratio:0.25});
  assert.ok(b.report.encodedTriangles<a.report.encodedTriangles);
  assert.ok(b.report.aresBytes<a.report.aresBytes);
  assert.ok(b.report.heldOut[0].decodedAres.coverage>0.4);
  assert.ok(b.report.heldOut[0].decodedAres.coveredPsnrDb>30);
});
