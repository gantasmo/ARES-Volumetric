// Runs several fusion settings on one capture, computing the plane-sweep depth maps once.
// Usage: node tools/reconstruct/fuse-sweep.mjs <capture.json> <out-dir> '<sweep options JSON>' '<variants JSON: {name: options}>'
// Each variant writes <out-dir>/<name>/ with scene.ares, report.json and held-out renders.
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { join } from 'node:path';
import { loadDataset } from './dataset.mjs';
import { computeDepthSeeds } from './fuse.mjs';
import { runExperiment, rgbPng } from './experiment.mjs';

const [capture, out, sweepJson = '{}', variantsJson = '{"default":{}}'] = process.argv.slice(2);
const sweep = JSON.parse(sweepJson), variants = JSON.parse(variantsJson);
const { views } = await loadDataset(capture, { maxSide: sweep.maxSide ?? 4096 });
await mkdir(out, { recursive: true });
const cachePath = join(out, 'seeds.bin'), metaPath = join(out, 'seeds.json');
let seeds, skipped, sweepMs = 0;
try {
  const meta = JSON.parse(await readFile(metaPath, 'utf8'));
  if (JSON.stringify(meta.sweep) !== JSON.stringify(sweep)) throw new Error('sweep settings changed');
  const bin = await readFile(cachePath), byId = new Map(views.map(v => [v.id, v]));
  seeds = meta.seeds.map(s => ({ reference: byId.get(s.id), xs: s.xs, ys: s.ys,
    depths: new Float32Array(bin.buffer.slice(bin.byteOffset + s.offset, bin.byteOffset + s.offset + s.count * 4)), stats: s.stats }));
  skipped = meta.skipped; sweepMs = meta.sweepMs;
  console.log(`[fuse-sweep] loaded ${seeds.length} cached depth maps`);
} catch {
  const t0 = performance.now();
  ({ seeds, skipped } = computeDepthSeeds(views, { ...sweep, onProgress: e => console.log(`[fuse-sweep] depth ${e.index + 1}/${e.total}`) }));
  sweepMs = performance.now() - t0;
  let offset = 0; const parts = [], meta = [];
  for (const s of seeds) { meta.push({ id: s.reference.id, xs: s.xs, ys: s.ys, offset, count: s.depths.length, stats: s.stats }); parts.push(Buffer.from(s.depths.buffer, s.depths.byteOffset, s.depths.byteLength)); offset += s.depths.byteLength; }
  await writeFile(cachePath, Buffer.concat(parts));
  await writeFile(metaPath, JSON.stringify({ sweep, sweepMs, skipped, seeds: meta }));
}
for (const [name, opts] of Object.entries(variants)) {
  const dir = join(out, name); await mkdir(dir, { recursive: true });
  const t0 = performance.now();
  const r = await runExperiment(views, { ...sweep, ...opts, mode: 'fused', seeds: { seeds, skipped } });
  const fuseMs = performance.now() - t0;
  await writeFile(join(dir, 'scene.ares'), r.bytes);
  for (let i = 0; i < r.renders.length; i++) {
    await writeFile(join(dir, `held-out-${i}.png`), rgbPng(r.renders[i]));
    await writeFile(join(dir, `target-${i}.png`), rgbPng(views.find(v => v.id === r.renders[i].id)));
  }
  const report = { ...r.report, variant: name, variantOptions: opts, timingsMs: { ...r.report.timingsMs, sweepCached: sweepMs, fuseAndEncodeAndEval: fuseMs } };
  await writeFile(join(dir, 'report.json'), JSON.stringify(report, null, 2) + '\n');
  const h = r.report.heldOut.map(x => x.decodedAres), mean = k => h.reduce((s, x) => s + x[k], 0) / h.length;
  console.log(JSON.stringify({ variant: name, bytes: r.bytes.length, atlasBytes: r.report.atlasBytes, triangles: r.report.encodedTriangles,
    charts: r.result.stats.charts, atlas: `${r.result.stats.atlasWidth}x${r.result.stats.atlasHeight}`, baked: +r.result.stats.bakedTexels.toFixed(3),
    coverage: +(100 * mean('coverage')).toFixed(2), coveredDb: +mean('coveredPsnrDb').toFixed(2), fuseS: +(fuseMs / 1000).toFixed(1) }));
}
