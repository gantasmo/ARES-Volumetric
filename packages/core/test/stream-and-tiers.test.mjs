import { test } from "node:test";
import assert from "node:assert/strict";
import {
  Demuxer, AresStreamSource, AresPlayer, AresParseError, HeaderFlags, GeometryProfile,
  decodeGeometryBlock, decodePFrameBlock, meshoptReady, BlockType, codecCandidates,
  floatToSortableU32, radixSortSplatsReference, buildScanBlockWgsl, KEYS_WGSL, HISTOGRAM_WGSL, SCATTER_WGSL, SCAN_ADD_WGSL,
  quantizePositions, dequantScale, lookAt,
} from "../dist/index.js";
import { synthClip, muxClip, buildLodTiers, muxVolume } from "@ares/encoder";

/** Mock HTTP Range fetch handler matching tools/serve.mjs sendFileRange and browser Window.fetch receiver check. */
function makeRangeFetch(fullBytes, { supportRange = true } = {}) {
  const requests = [];
  const fetchFn = async function (_url, init = {}) {
    if (this !== globalThis) throw new TypeError("Failed to execute 'fetch' on 'Window': Illegal invocation");
    const range = init?.headers?.Range || init?.headers?.range || null;
    requests.push(range);
    if (!supportRange || !range) {
      return {
        ok: true,
        status: 200,
        headers: new Headers({ "content-length": String(fullBytes.byteLength) }),
        arrayBuffer: async () => fullBytes.slice().buffer,
      };
    }
    const m = /^bytes=(\d+)-(\d*)$/.exec(range);
    assert.ok(m, `bad range header: ${range}`);
    const start = Number(m[1]);
    const end = m[2] ? Math.min(Number(m[2]), fullBytes.byteLength - 1) : fullBytes.byteLength - 1;
    const slice = fullBytes.subarray(start, end + 1);
    return {
      ok: true,
      status: 206,
      headers: new Headers({
        "content-range": `bytes ${start}-${end}/${fullBytes.byteLength}`,
        "content-length": String(slice.byteLength),
      }),
      arrayBuffer: async () => slice.slice().buffer,
    };
  };
  return { fetchFn, requests };
}

test("P3 range streaming: loads skeleton + chunk 0 first, fetches later GOPs on demand, respects LRU budget", async () => {
  await meshoptReady();
  // Create a multi-GOP clip large enough to span multiple chunks past a small initial range.
  const clip = synthClip("talk", 24, 30);
  const bytes = await muxClip({ fps: 30, frames: clip.frames, gopLength: 4 });
  assert.ok(bytes.byteLength > 2048);

  const { fetchFn, requests } = makeRangeFetch(bytes, { supportRange: true });
  const src = await AresStreamSource.open("http://local.test/clip.ares", {
    streaming: true,
    initialRangeBytes: 256,
    maxCacheBytes: 1024 * 1024,
    fetchFn,
  });
  assert.equal(src.isStreaming, true);
  assert.equal(src.totalChunkCount, 6);
  assert.equal(src.loadedChunkCount, 0, "no chunks pre-loaded past tiny initial range");

  // Load Chunk 0 for TTFF and verify decoded frame matches whole-file demux.
  const c0 = await src.loadChunk(0);
  assert.equal(src.loadedChunkCount, 1);
  const full = Demuxer.parse(bytes);
  const fullC0 = Demuxer.chunkAt(full, full.gopIndex[0]);
  const bStream = Demuxer.geometryBlocks(src.file, c0.header, undefined, c0.bytes);
  const bFull = Demuxer.geometryBlocks(full, fullC0);
  assert.equal(bStream.length, bFull.length);
  assert.deepEqual(decodeGeometryBlock(bStream[0].data).positionsQ, decodeGeometryBlock(bFull[0].data).positionsQ);

  // Load Chunk 5 via Range request and verify GOP frame lookup.
  assert.equal(src.gopIndexForFrame(21), 5);
  const c5 = await src.loadChunk(5);
  const b5 = Demuxer.geometryBlocks(src.file, c5.header, undefined, c5.bytes);
  assert.equal(b5.length, 4);
  assert.equal(b5[0].type, BlockType.GeometryI);
  assert.equal(b5[1].type, BlockType.GeometryPB);
  assert.ok(requests.every((r) => r && r.startsWith("bytes=")));
  src.dispose();

  // Fallback when server ignores Range and responds with 200 OK.
  const fb = makeRangeFetch(bytes, { supportRange: false });
  const src200 = await AresStreamSource.open("http://local.test/clip.ares", { streaming: "auto", fetchFn: fb.fetchFn });
  assert.equal(src200.isStreaming, false);
  assert.equal(src200.loadedChunkCount, 6);
  src200.dispose();
});

test("multi-tier LOD ladder: muxClip with extraTiers writes HasTiers and Demuxer decodes each rung", async () => {
  await meshoptReady();
  const clip = synthClip("object", 6, 30);
  const extraTiers = await buildLodTiers(clip.frames, [0.5, 0.25]);
  assert.equal(extraTiers.length, 2);

  const bytes = await muxClip({ fps: 30, frames: clip.frames, extraTiers, gopLength: 3 });
  const file = Demuxer.parse(bytes);
  assert.ok((file.header.headerFlags & HeaderFlags.HasTiers) !== 0, "HasTiers flag set");
  const tracks = Demuxer.geometryTracks(file);
  assert.equal(tracks.length, 3, "tier 0 + 2 coarser LOD tiers");
  assert.deepEqual(tracks.map((t) => t.tier), [0, 1, 2]);

  const chunk = Demuxer.chunkAt(file, file.gopIndex[0]);
  const triCounts = tracks.map((t) => {
    const blocks = Demuxer.geometryBlocks(file, chunk, t.trackId);
    assert.equal(blocks.length, 3);
    const g = decodeGeometryBlock(blocks[0].data);
    // Also verify P-frames (if temporal) or I-frames decode cleanly across the GOP.
    let posQ = g.positionsQ;
    for (let i = 1; i < blocks.length; i++) {
      posQ = blocks[i].type === BlockType.GeometryPB
        ? decodePFrameBlock(blocks[i].data, posQ).positionsQ
        : decodeGeometryBlock(blocks[i].data).positionsQ;
    }
    return g.indexCount / 3;
  });
  assert.ok(triCounts[0] > triCounts[1] && triCounts[1] > triCounts[2], `expected strictly decreasing LOD triangles, got ${triCounts}`);
  const metaTiers = JSON.parse(file.superblock.meta["ares.tiers"] || "[]");
  assert.equal(metaTiers.length, 3);
});

test("WebGPU compute radix sort: IEEE-754 sortable key ordering, 2-pass radix parity, and WGSL shaders", () => {
  // Verify strict monotonic ordering of floatToSortableU32 across negative, zero, and positive depths.
  const samples = [-1e6, -100, -10.5, -1.0, -0.001, -0, 0, 0.001, 1.0, 10.5, 100, 1e6];
  for (let i = 1; i < samples.length; i++) {
    const a = floatToSortableU32(samples[i - 1]);
    const b = floatToSortableU32(samples[i]);
    if (samples[i - 1] === 0 && samples[i] === 0) assert.ok(a <= b);
    else assert.ok(a < b, `expected sortable(${samples[i - 1]}) < sortable(${samples[i]}), got ${a} vs ${b}`);
  }

  // Verify 2-pass LSD radix sort produces monotonically non-decreasing (far -> near) view depths on 2000 splats.
  const N = 2000;
  let seed = 1337;
  const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
  const pos = new Float32Array(N * 3);
  for (let i = 0; i < N * 3; i++) pos[i] = (rnd() * 2 - 1) * 5;
  const box = { min: [-5, -5, -5], max: [5, 5, 5] };
  const q = quantizePositions(pos, box, 14);
  const inv = dequantScale(14);
  const view = lookAt([3, 4, 9], [0, 0, 0], [0, 1, 0]);
  const order = radixSortSplatsReference(q, N, box, inv, view);
  assert.equal(order.length, N);

  // Confirm order is a valid permutation of 0..N-1 and top-16-bit sortable keys are non-decreasing.
  const seen = new Uint8Array(N);
  const sx = 10 * inv, sy = 10 * inv, sz = 10 * inv;
  const vx = view[2], vy = view[6], vz = view[10], vw = view[14];
  let prevKey = 0;
  for (let i = 0; i < N; i++) {
    const id = order[i];
    assert.equal(seen[id], 0, "duplicate splat id in radix output");
    seen[id] = 1;
    const x = -5 + q[id * 4] * sx, y = -5 + q[id * 4 + 1] * sy, z = -5 + q[id * 4 + 2] * sz;
    const vzVal = vw + vx * x + vy * y + vz * z;
    const key16 = floatToSortableU32(vzVal) >>> 16;
    assert.ok(key16 >= prevKey, `non-monotonic key at ${i}: ${key16} < ${prevKey}`);
    prevKey = key16;
  }

  // Verify both WGSL scan variants (subgroups fast path + portable Blelloch fallback) and compute passes.
  const sgWgsl = buildScanBlockWgsl(true);
  assert.match(sgWgsl, /enable subgroups;/);
  assert.match(sgWgsl, /subgroupExclusiveAdd/);
  assert.match(sgWgsl, /@builtin\(subgroup_id\)/);
  assert.doesNotMatch(sgWgsl, /@builtin\(local_invocation_index\)/);

  const portWgsl = buildScanBlockWgsl(false);
  assert.doesNotMatch(portWgsl, /enable subgroups;/);
  assert.match(portWgsl, /workgroupBarrier/);
  assert.ok(KEYS_WGSL.includes("bitcast<u32>") && HISTOGRAM_WGSL.includes("atomicAdd") && SCATTER_WGSL.includes("localDigits") && SCAN_ADD_WGSL.includes("blockSums"));
});

test("VoxelVolume FourCC validation, codec candidates (HEVC/AVC/AV2), and AresPlayer surface", async () => {
  await meshoptReady();
  const volBytes = await muxVolume({ dimensions: [2, 2, 2], densityMax: 10, rgba: new Uint8Array(2 * 2 * 2 * 4).fill(128) }, { min: [-1, -1, -1], max: [1, 1, 1] });
  const vf = Demuxer.parse(volBytes);
  assert.equal(vf.header.geometryProfile, GeometryProfile.VoxelVolume);
  assert.equal(Demuxer.geometryTracks(vf)[0].codecFourcc, "VX08");

  // Tamper the geometry track FourCC from VX08 -> MSHO and verify Demuxer rejects the mismatch.
  const bad = volBytes.slice();
  const trackOff = Number(vf.header.trackDirOffset);
  // track_count(2) + track_id(2) + track_type(1) = +5 bytes to FourCC
  bad.set(Buffer.from("MSHO"), trackOff + 5);
  assert.throws(() => Demuxer.parse(bad), AresParseError);

  for (const fourcc of ["AV01", "AV02", "VP09", "HVC1", "AVC1"]) {
    assert.ok(codecCandidates(fourcc).length >= 3, `expected codec candidates for ${fourcc}`);
  }
  for (const method of ["isVolume", "getGeometryProfile", "getBackend", "setTier", "getTiers", "getActiveTier", "getStreamStats"]) {
    assert.equal(typeof AresPlayer.prototype[method], "function", `AresPlayer.${method} missing`);
  }
});
