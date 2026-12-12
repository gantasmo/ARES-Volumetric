// Prints one row per reconstruction output directory: size, triangles, time,
// and held-out coverage and PSNR of the decoded ARES file (mean over views).
// Usage: node tools/reconstruct/summarize.mjs <run-dir> [<run-dir> ...]
import { readFile } from 'node:fs/promises';
import { join, basename } from 'node:path';

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const rows = [];
for (const dir of process.argv.slice(2)) {
  const r = JSON.parse(await readFile(join(dir, 'report.json'), 'utf8'));
  const h = r.heldOut.map((v) => v.decodedAres);
  const p = r.parameters, m = r.multiview ?? {};
  rows.push({
    run: basename(dir),
    size: `${r.sourceImages[0].width}x${r.sourceImages[0].height}`,
    cost: p.cost ?? 'ssd', support: m.supportMode ?? 'nearest',
    triangles: r.encodedTriangles, bytes: r.aresBytes,
    reconS: +(r.timingsMs.reconstruction / 1000).toFixed(1),
    coverage: +(100 * mean(h.map((v) => v.coverage))).toFixed(2),
    coveredDb: +mean(h.map((v) => v.coveredPsnrDb)).toFixed(2),
    fullDb: +mean(h.map((v) => v.fullFrameBlackBackgroundPsnrDb)).toFixed(2),
  });
}
console.table(rows);
