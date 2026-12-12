/**
 * ARES muxer — assembles a full intra-only mesh container (spec §11).
 * Layout:  [header 64B][superblock][gop index][track dir][texture blob][chunks…]
 * Each chunk is one GOP of intra geometry blocks (P1 has no P/B frames).
 */
import {
  H, HEADER_SIZE, MAGIC_BYTES, VERSION_MAJOR, VERSION_MINOR, crc32,
  GeometryProfile, TextureCodec, IntraCodec, EntropyCodec, BlockType, TrackType, HeaderFlags,
  FourCC, CHUNK_MAGIC, TextureBlobFormat, ByteWriter, quantizePositions, type Aabb,
} from "@ares/core";
import { encodeGeometryBlock, encodePFrameBlock, computeSmoothNormals, meshoptEncoderReady, type EncodeMeshFrame } from "./geometry-encode.js";
import { decimateFrame, simplifierReady } from "./decimate.js";
import { buildTemporalGops, type TemporalOptions, type TemporalGop } from "./temporal.js";
import { encodeSplatStateBlock, encodeSplatPBlock, quantizeSplatFrame, matchSplatsByIndex, matchSplatsNearest, orderForPFrame, splatAabb, mortonOrder, permuteSplatFrame, type SplatFrame, type SplatTemporalOptions } from "./splat-frame.js";
import { buildAudioBlock, packetsInWindow, type AudioTrackData } from "./audio-mux.js";
import { openSync, closeSync, writeSync, readSync, rmSync } from "node:fs";
import { encodeVolumeBlock } from './volume-encode.js';
import type { VoxelVolume } from '@ares/core';

/** Static, directly reconstructed RGB-density field in the ARES volume profile. */
export async function muxVolume(volume: VoxelVolume, box: Aabb, meta: Record<string,string> = {}): Promise<Uint8Array> {
  if (![...box.min,...box.max].every(Number.isFinite) || box.min.some((v,i)=>v>=box.max[i]!)) throw new Error('Invalid volume bounds');
  const payload=await encodeVolumeBlock(volume);
  const bytes=assembleChunk(0n,1,box,[{type:BlockType.GeometryI,trackId:0,payload}]);
  return layoutFile({fps:1,meta},[{bytes,startPts:0n,frameStart:0,frameCount:1}],box,14,1,0,
    GeometryProfile.VoxelVolume,FourCC.Voxel,{temporalFrames:0,intraFrames:1,meanTrackError:0}).bytes;
}

export interface MuxTextureVideo {
  fourcc: string; // "VP09" | "AV01"
  width: number;
  height: number;
  /** one entry per GOP, aligned to the geometry GOPs; each holds that GOP's coded frames */
  gops: { frames: { data: Uint8Array; isKey: boolean }[] }[];
}

export interface MuxLodTier {
  /** Ascending tier index (>= 1; tier 0 is always `clip.frames`). */
  tier: number;
  /** Same frame count as `clip.frames`, simplified/decimated for this LOD rung. */
  frames: EncodeMeshFrame[];
  /** Optional metadata label (e.g. "0.5x") and decimation ratio recorded in superblock.meta["ares.tiers"]. */
  label?: string;
  ratio?: number;
}

/** Build coarser LOD tier frame sequences from full-resolution frames using meshopt simplification. */
export async function buildLodTiers(frames: EncodeMeshFrame[], ratios: number[]): Promise<MuxLodTier[]> {
  const clean = [...new Set(ratios.filter((r) => Number.isFinite(r) && r > 0 && r < 1))].sort((a, b) => b - a);
  if (!clean.length) return [];
  await simplifierReady();
  return clean.map((ratio, i) => ({
    tier: i + 1,
    ratio,
    label: `${Math.round(ratio * 100)}%`,
    frames: frames.map((f) => decimateFrame(f, ratio)),
  }));
}

export interface MuxClip {
  fps: number;
  /** Mesh profile frames (spec §6.2–§6.7). Mutually exclusive with `splatFrames`. */
  frames?: EncodeMeshFrame[];
  /** Optional coarser LOD tiers packed into the same GOP chunks (spec §9.3, §11.5). */
  extraTiers?: MuxLodTier[];
  /** Splat profile frames (spec §6.8): one intra block per frame, chunked at gopLength. */
  splatFrames?: SplatFrame[];
  /** Splat profile: cap on the SH degree carried (0–3, default: what the frames have). */
  shDegree?: number;
  /** Splat profile: Morton-order splats within each frame for stream coherence (default true). */
  splatMorton?: boolean;
  /** Splat profile: opacity threshold for the quantization AABB (outlier haze; default 0 = all). */
  splatBoxMinAlpha?: number;
  /** Dynamic splat profile (P-frames with deltas + births/deaths); default mode "auto". */
  splatTemporal?: SplatTemporalOptions;
  gopLength?: number;        // frames per chunk (default 30)
  quantBitsPos?: number;     // default 14
  /** Audio track (spec §11.5 OPUS): packets are laid into the chunk whose span holds their pts. */
  audio?: AudioTrackData;
  meta?: Record<string, string>;
  texture?: { png: Uint8Array; width: number; height: number };  // still atlas (spec §7.7)
  textureVideo?: MuxTextureVideo;                                 // video track (spec §7.1)
  /** P2 temporal geometry (spec §8.3): persistent topology + P-frame deltas + jitter smoothing */
  temporal?: Partial<Omit<TemporalOptions, "gopLength">>;
}

interface EncodedChunk { bytes: Uint8Array; startPts: bigint; frameStart: number; frameCount: number; }

export interface MuxResult { bytes: Uint8Array; temporalFrames: number; intraFrames: number; meanTrackError: number; }

export async function muxClip(clip: MuxClip): Promise<Uint8Array> {
  return (await muxClipWithStats(clip)).bytes;
}

export async function muxClipWithStats(clip: MuxClip): Promise<MuxResult> {
  await meshoptEncoderReady();
  if (clip.splatFrames) return muxSplatClip(clip);
  const bits = clip.quantBitsPos ?? 14;
  const gopLength = clip.gopLength ?? 30;
  const meshFrames = clip.frames ?? [];
  const frameCount = meshFrames.length;
  if (!frameCount) throw new Error("muxClip: no frames");
  const usPerFrame = 1e6 / clip.fps;

  // Temporal plan (P2). With no temporal opts + varying topology this is all-intra (P1 behaviour);
  // with stable topology or track:true it produces I-frame + P-frame GOPs.
  const gops = buildTemporalGops(meshFrames, {
    gopLength,
    track: clip.temporal?.track ?? false,
    smoothTemporal: clip.temporal?.smoothTemporal ?? 0,
    smoothSpatial: clip.temporal?.smoothSpatial ?? 0,
    forceIntra: clip.temporal?.forceIntra ?? false,
  });
  const globalBox = gops.reduce((acc, g) => acc ? unionBox(acc, g.gopBox) : g.gopBox, null as Aabb | null)!;

  let temporalFrames = 0, intraFrames = 0, errAcc = 0, errN = 0;
  const chunks: EncodedChunk[] = [];

  // Texture frames are addressed by FRAME INDEX, never by chunk ordinal.
  //
  // This used to be `clip.textureVideo.gops[chunkIdx]` — texture GOP i onto geometry chunk i — which
  // silently assumed the two chunkings agree. They only agree when geometry is chunked uniformly at
  // gopLength. The moment the temporal planner splits a GOP at a topology reset (it must: a P-frame
  // cannot cross a topology change), geometry gets MORE chunks than the texture has GOPs and every
  // pairing after the first is wrong. Measured on the 4910-frame SVF clip: 938 geometry chunks vs 164
  // texture GOPs — chunk 1 covered geometry frames 1-5 but carried texture frames 30-59, and chunks
  // 164+ got no texture at all. That is a wrong texture on essentially every frame, and it is exactly
  // why the temporal path had to be forced off with --no-temporal.
  //
  // The texture GOPs are a flat, in-order sequence covering frame 0..frameCount-1, so flattening and
  // slicing by the chunk's own frame range is correct for ANY chunking, uniform or not.
  const texFrames = clip.textureVideo ? clip.textureVideo.gops.flatMap((g) => g.frames) : null;
  if (texFrames && texFrames.length !== meshFrames.length) {
    // Don't paper over it: a mismatch here means some frame would silently ship the wrong texture.
    throw new Error(`texture/geometry frame count mismatch: ${texFrames.length} coded texture frames for ${meshFrames.length} geometry frames`);
  }

  const extraTiers = (clip.extraTiers ?? []).slice().sort((a, b) => a.tier - b.tier);
  for (const t of extraTiers) {
    if (t.tier < 1 || t.tier > 240) throw new Error(`extraTier tier must be in 1..240, got ${t.tier}`);
    if (t.frames.length !== meshFrames.length) throw new Error(`extraTier ${t.tier} frame count ${t.frames.length} != ${meshFrames.length}`);
  }

  gops.forEach((gop, chunkIdx) => {
    const start = gop.frameStart;
    const gopBox = gop.gopBox;
    const g = encodeMeshGopBlocks(gop, bits, 0);
    const blocks = g.blocks;
    const framesInChunk = g.frames;
    if (gop.temporal) temporalFrames += g.frames; else intraFrames += g.frames;
    if (gop.temporal && gop.trackError) { errAcc += gop.trackError; errN++; }

    // Coarser LOD tiers ride inside the same GOP chunk under distinct track IDs (10 + tier),
    // quantized over the same chunk AABB so switching tiers needs no global re-framing.
    for (const et of extraTiers) {
      const subFrames = et.frames.slice(start, start + framesInChunk);
      const subGops = buildTemporalGops(subFrames, {
        gopLength: framesInChunk,
        track: clip.temporal?.track ?? false,
        smoothTemporal: clip.temporal?.smoothTemporal ?? 0,
        smoothSpatial: clip.temporal?.smoothSpatial ?? 0,
        forceIntra: clip.temporal?.forceIntra ?? false,
      });
      const trackId = 10 + et.tier;
      for (const sg of subGops) {
        const subBlocks = encodeMeshGopBlocks({ ...sg, gopBox }, bits, trackId).blocks;
        for (const sb of subBlocks) blocks.push(sb);
      }
    }

    // This chunk's OWN frames, by index — see the note above the loop.
    const tframes = texFrames ? texFrames.slice(start, start + framesInChunk) : null;
    if (tframes && tframes.length) blocks.push({ type: BlockType.TextureColor, trackId: 1, payload: buildTextureBlock(tframes) });
    const startPts = BigInt(Math.round(start * usPerFrame));
    if (clip.audio) {
      const isLast = chunkIdx === gops.length - 1;
      const a0 = Math.round(start * usPerFrame), a1 = isLast ? Infinity : Math.round((start + framesInChunk) * usPerFrame);
      const pk = packetsInWindow(clip.audio.packets, chunkIdx === 0 ? -Infinity : a0, a1);
      if (pk.length) blocks.push({ type: BlockType.Audio, trackId: 2, payload: buildAudioBlock(pk, a0) });
    }
    chunks.push({ bytes: assembleChunk(startPts, framesInChunk, gopBox, blocks), startPts, frameStart: start, frameCount: framesInChunk });
  });

  const extraMeta: Record<string, string> = { ...(clip.meta ?? {}) };
  if (extraTiers.length) {
    const avgTris = (fs: EncodeMeshFrame[]) => Math.round(fs.reduce((s, f) => s + f.indices.length / 3, 0) / Math.max(1, fs.length));
    extraMeta["ares.tiers"] = JSON.stringify([
      { tier: 0, trackId: 0, label: "100%", ratio: 1, avgTriangles: avgTris(meshFrames) },
      ...extraTiers.map((t) => ({ tier: t.tier, trackId: 10 + t.tier, label: t.label ?? `tier-${t.tier}`, ratio: t.ratio ?? null, avgTriangles: avgTris(t.frames) })),
    ]);
  }
  const tierTracks = extraTiers.map((t) => ({ trackId: 10 + t.tier, tier: t.tier }));
  return layoutFile({ ...clip, meta: extraMeta }, chunks, globalBox, bits, gopLength, 0, GeometryProfile.MeshIPB, FourCC.Meshopt, { temporalFrames, intraFrames, meanTrackError: errN ? errAcc / errN : 0 }, tierTracks);
}

type ChunkBlock = { type: BlockType; trackId: number; payload: Uint8Array };

/** One planned GOP -> its geometry blocks (I + P for a persistent-topology GOP, all I otherwise). */
function encodeMeshGopBlocks(gop: TemporalGop, bits: number, trackId = 0): { blocks: ChunkBlock[]; frames: number } {
  const gopBox = gop.gopBox;
  const blocks: ChunkBlock[] = [];
  if (gop.temporal && gop.framePositions && gop.uvs && gop.indices) {
    const fp = gop.framePositions;
    const fuv = gop.frameUvs; // per-frame UVs when tracked (else undefined → UVs constant)
    const vcount = fp[0]!.length / 3;
    const posQs = fp.map((p) => quantizePositions(p, gopBox, bits));
    const normals = fp.map((p) => computeSmoothNormals(p, gop.indices!)); // smooth per-frame normals
    // I-frame (full: positions[0] + uvs[0] + normals[0] + persistent indices)
    blocks.push({ type: BlockType.GeometryI, trackId, payload: encodeGeometryBlock({ positions: fp[0]!, uvs: fuv ? fuv[0]! : gop.uvs, normals: normals[0], indices: gop.indices }, gopBox, bits) });
    // P-frames (position deltas + [per-frame UVs when re-atlased] + normals)
    for (let f = 1; f < posQs.length; f++) blocks.push({ type: BlockType.GeometryPB, trackId, payload: encodePFrameBlock(posQs[f - 1]!, posQs[f]!, vcount, normals[f], fuv ? fuv[f]! : undefined) });
    return { blocks, frames: fp.length };
  }
  const member = gop.frames!;
  // Intra path re-uploads topology every frame → meshopt vertex reorder is lossless & free here (C1).
  for (const fr of member) blocks.push({ type: BlockType.GeometryI, trackId, payload: encodeGeometryBlock({ ...fr, normals: computeSmoothNormals(fr.positions, fr.indices) }, gopBox, bits, /*reorder*/ true) });
  return { blocks, frames: member.length };
}

export interface MeshClipWriterOptions {
  /** Final .ares path. Chunks accumulate in `<out>.chunks.tmp` next to it until finish(). */
  out: string;
  fps: number;
  gopLength?: number;
  quantBitsPos?: number;
  audio?: AudioTrackData;
  /** Texture video track identity; the coded frames arrive GOP by GOP through writeGop. */
  textureVideo?: { fourcc: string; width: number; height: number };
  temporal?: Partial<Omit<TemporalOptions, "gopLength">>;
}

export interface MeshClipWriterResult { sizeBytes: number; frames: number; chunks: number; temporalFrames: number; intraFrames: number; }

/**
 * The mesh muxer for clips that do not fit in memory. muxClip holds every frame and the whole
 * output in one buffer, which caps a clip at a few hundred frames of dense geometry; this writes
 * one GOP at a time. Encoded chunks append to a scratch file; finish() knows the chunk count and
 * the clip bounds, lays out header + superblock + GOP index + track directory, and copies the
 * chunks in behind them. The file it produces is byte-for-byte the layout muxClip produces.
 *
 * `finish({ translate })` shifts the whole clip by moving every chunk's quantisation box: positions
 * are stored relative to their box, so a translation that is only known once the last frame has
 * been seen (centring on the clip's bounds) costs no re-encode.
 */
export class MeshClipWriter {
  private readonly tmpPath: string;
  private fd: number;
  private readonly index: { startPts: bigint; frameStart: number; frameCount: number; length: number }[] = [];
  private globalBox: Aabb | null = null;
  private frameCount = 0;
  private tmpBytes = 0;
  private temporalFrames = 0;
  private intraFrames = 0;
  private pending: { frames: EncodeMeshFrame[]; tex: { data: Uint8Array; isKey: boolean }[] | null } | null = null;
  private readonly bits: number;
  private readonly gopLength: number;

  private constructor(private readonly opts: MeshClipWriterOptions) {
    this.bits = opts.quantBitsPos ?? 14;
    this.gopLength = opts.gopLength ?? 30;
    this.tmpPath = opts.out + ".chunks.tmp";
    this.fd = openSync(this.tmpPath, "w+");
  }

  static async open(opts: MeshClipWriterOptions): Promise<MeshClipWriter> {
    await meshoptEncoderReady();
    return new MeshClipWriter(opts);
  }

  /** Append the next `frames.length` (<= gopLength) frames, with their coded texture frames. */
  writeGop(frames: EncodeMeshFrame[], tex: { data: Uint8Array; isKey: boolean }[] | null): void {
    if (!frames.length) return;
    if (frames.length > this.gopLength) throw new Error(`MeshClipWriter: ${frames.length} frames exceed the GOP length ${this.gopLength}`);
    if (tex && tex.length !== frames.length) throw new Error(`texture/geometry frame count mismatch: ${tex.length} coded texture frames for ${frames.length} geometry frames`);
    // Held back one call: the audio window of the LAST chunk runs to infinity, and only the next
    // call (or finish) says whether this one was last.
    if (this.pending) this.flush(false);
    this.pending = { frames, tex };
  }

  private flush(isLast: boolean): void {
    const { frames, tex } = this.pending!;
    this.pending = null;
    const usPerFrame = 1e6 / this.opts.fps;
    const base = this.frameCount;
    const gops = buildTemporalGops(frames, {
      gopLength: this.gopLength,
      track: this.opts.temporal?.track ?? false,
      smoothTemporal: this.opts.temporal?.smoothTemporal ?? 0,
      smoothSpatial: this.opts.temporal?.smoothSpatial ?? 0,
      forceIntra: this.opts.temporal?.forceIntra ?? false,
    });
    gops.forEach((gop, gi) => {
      const g = encodeMeshGopBlocks(gop, this.bits);
      if (gop.temporal) this.temporalFrames += g.frames; else this.intraFrames += g.frames;
      const start = base + gop.frameStart;
      const blocks = g.blocks;
      if (tex) blocks.push({ type: BlockType.TextureColor, trackId: 1, payload: buildTextureBlock(tex.slice(gop.frameStart, gop.frameStart + g.frames)) });
      if (this.opts.audio) {
        const lastChunk = isLast && gi === gops.length - 1;
        const a0 = Math.round(start * usPerFrame), a1 = lastChunk ? Infinity : Math.round((start + g.frames) * usPerFrame);
        const pk = packetsInWindow(this.opts.audio.packets, start === 0 ? -Infinity : a0, a1);
        if (pk.length) blocks.push({ type: BlockType.Audio, trackId: 2, payload: buildAudioBlock(pk, a0) });
      }
      const startPts = BigInt(Math.round(start * usPerFrame));
      const bytes = assembleChunk(startPts, g.frames, gop.gopBox, blocks);
      for (let put = 0; put < bytes.length; ) put += writeSync(this.fd, bytes, put, bytes.length - put, this.tmpBytes + put);
      this.tmpBytes += bytes.length;
      this.index.push({ startPts, frameStart: start, frameCount: g.frames, length: bytes.length });
      this.globalBox = this.globalBox ? unionBox(this.globalBox, gop.gopBox) : gop.gopBox;
    });
    this.frameCount += frames.length;
  }

  /** Clip bounds over everything written so far (before any finish-time translation). */
  bounds(): Aabb | null {
    if (this.pending) this.flush(false);
    return this.globalBox;
  }

  finish(o: { meta?: Record<string, string>; translate?: [number, number, number] } = {}): MeshClipWriterResult {
    if (this.pending) this.flush(true);
    if (!this.frameCount || !this.globalBox) { this.abort(); throw new Error("muxClip: no frames"); }
    const tr = o.translate ?? [0, 0, 0];
    const shift = (b: Aabb): Aabb => ({ min: [b.min[0] + tr[0], b.min[1] + tr[1], b.min[2] + tr[2]], max: [b.max[0] + tr[0], b.max[1] + tr[1], b.max[2] + tr[2]] });
    const tv = this.opts.textureVideo ? { ...this.opts.textureVideo, gops: [] } : undefined;
    const usPerFrame = 1e6 / this.opts.fps;

    const { bytes: sb } = writeSuperblock(shift(this.globalBox), this.bits, this.gopLength, 0, o.meta ?? {}, undefined, tv);
    const trackDir = writeTrackDir(FourCC.Meshopt, undefined, tv, this.opts.audio);
    const gopIndexSize = 4 + this.index.length * (8 + 4 + 2 + 2 + 8 + 4);
    const superblockOffset = HEADER_SIZE;
    const gopIndexOffset = superblockOffset + sb.length;
    const trackDirOffset = gopIndexOffset + gopIndexSize;
    const firstChunkOffset = trackDirOffset + trackDir.length;

    const gi = new ByteWriter(gopIndexSize);
    gi.u32(this.index.length);
    let offset = firstChunkOffset;
    for (const c of this.index) {
      gi.u64(c.startPts).u32(c.frameStart).u16(c.frameCount).u16(0).u64(BigInt(offset)).u32(c.length);
      offset += c.length;
    }
    const header = writeHeader({
      fps: this.opts.fps, frameCount: this.frameCount, durationUs: BigInt(Math.round(this.frameCount * usPerFrame)),
      superblockOffset, gopIndexOffset, trackDirOffset, firstChunkOffset,
      textureCodec: tv ? (tv.fourcc === "AV01" ? TextureCodec.AV1 : TextureCodec.VP9) : TextureCodec.None,
      profile: GeometryProfile.MeshIPB,
      flags: this.opts.audio ? HeaderFlags.HasAudio : 0,
    });

    const out = openSync(this.opts.out, "w");
    try {
      let pos = 0;
      const put = (b: Uint8Array) => { for (let n = 0; n < b.length; ) n += writeSync(out, b, n, b.length - n, pos + n); pos += b.length; };
      put(header); put(sb); put(gi.finish()); put(trackDir);
      // Chunk header: magic 4, pts 8, frame_count 2, reserved 2, then box min (3 x f32) and max.
      const BOX_AT = 16;
      let src = 0;
      for (const c of this.index) {
        const buf = new Uint8Array(c.length);
        for (let got = 0; got < c.length; ) {
          const n = readSync(this.fd, buf, got, c.length - got, src + got);
          if (n <= 0) throw new Error(`MeshClipWriter: chunk scratch file ended at byte ${src + got}`);
          got += n;
        }
        if (tr[0] !== 0 || tr[1] !== 0 || tr[2] !== 0) {
          const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
          for (let k = 0; k < 3; k++) {
            dv.setFloat32(BOX_AT + k * 4, dv.getFloat32(BOX_AT + k * 4, true) + tr[k]!, true);
            dv.setFloat32(BOX_AT + 12 + k * 4, dv.getFloat32(BOX_AT + 12 + k * 4, true) + tr[k]!, true);
          }
        }
        put(buf);
        src += c.length;
      }
      return { sizeBytes: pos, frames: this.frameCount, chunks: this.index.length, temporalFrames: this.temporalFrames, intraFrames: this.intraFrames };
    } finally {
      closeSync(out);
      this.abort();
    }
  }

  /** Drop the scratch file. Safe to call twice; finish() calls it. */
  abort(): void {
    if (this.fd < 0) return;
    try { closeSync(this.fd); } catch { /* already closed */ }
    this.fd = -1;
    try { rmSync(this.tmpPath, { force: true }); } catch { /* best effort */ }
  }
}

/**
 * Splat profile (spec §6.8): every frame is one intra splat block; frames are chunked at gopLength
 * with a per-chunk AABB (positions quantize over it exactly like mesh vertices). Splats are
 * Morton-ordered per frame so meshopt's delta prediction sees spatial neighbours.
 */
async function muxSplatClip(clip: MuxClip): Promise<MuxResult> {
  const frames = clip.splatFrames!;
  const bits = clip.quantBitsPos ?? 14;
  const gopLength = clip.gopLength ?? 30;
  if (!frames.length) throw new Error("muxClip: no splat frames");
  const usPerFrame = 1e6 / clip.fps;
  let temporalFrames = 0, intraFrames = 0;
  const maxDegree = frames.reduce((m, f) => Math.max(m, f.sh ? f.shDegree : 0), 0);
  const shDegree = Math.max(0, Math.min(3, clip.shDegree ?? maxDegree, maxDegree));
  const chunks: EncodedChunk[] = [];
  let globalBox: Aabb | null = null;
  for (let start = 0; start < frames.length; start += gopLength) {
    const member = frames.slice(start, start + gopLength);
    const gopBox = member.reduce((acc, f) => { const b = splatAabb(f, clip.splatBoxMinAlpha ?? 0); return acc ? unionBox(acc, b) : b; }, null as Aabb | null)!;
    globalBox = globalBox ? unionBox(globalBox, gopBox) : gopBox;
    const blocks: { type: BlockType; trackId: number; payload: Uint8Array }[] = [];
    // Dynamic splat profile: P-frames chain off the previous frame's DECODED state (quantized
    // streams as the runtime holds them). Correspondence by index when the Gaussian set is
    // stable, else nearest neighbour; a frame that keeps too few survivors is coded intra.
    const tmode = clip.splatTemporal?.mode ?? "auto";
    const diagQ = Math.hypot((1 << bits) - 1, (1 << bits) - 1, (1 << bits) - 1);
    const radiusQ = Math.max(1, (clip.splatTemporal?.matchDist ?? 0.01) * diagQ);
    const minSurvive = clip.splatTemporal?.minSurvive ?? 0.5;
    let prevState: import("@ares/core").DecodedSplat | null = null;
    for (const f of member) {
      // Morton order only on frames coded intra; a P-frame keeps the previous order by construction.
      const fr = clip.splatMorton === false || (prevState && tmode !== "off") ? f : permuteSplatFrame(f, mortonOrder(f, gopBox));
      const q = quantizeSplatFrame(fr, gopBox, bits, shDegree);
      let coded = false;
      if (prevState && tmode !== "off" && prevState.shDegree === q.shDegree) {
        let match = null;
        if (tmode === "index" || tmode === "auto") {
          match = matchSplatsByIndex(prevState, q);
          if (match && tmode === "auto") {
            // Index correspondence must also be plausible: most splats within the match radius.
            let near = 0;
            for (let i = 0; i < q.count; i++) {
              const dx = q.positionsQ[i * 4]! - prevState.positionsQ[i * 4]!, dy = q.positionsQ[i * 4 + 1]! - prevState.positionsQ[i * 4 + 1]!, dz = q.positionsQ[i * 4 + 2]! - prevState.positionsQ[i * 4 + 2]!;
              if (dx * dx + dy * dy + dz * dz <= radiusQ * radiusQ * 4) near++;
            }
            if (near < q.count * 0.9) match = null;
          }
        }
        if (!match && (tmode === "nn" || tmode === "auto")) match = matchSplatsNearest(prevState, q, radiusQ);
        if (match && match.survivors >= Math.max(1, prevState.count * minSurvive)) {
          const { state, survivorPrev, deaths } = orderForPFrame(prevState, q, match);
          blocks.push({ type: BlockType.GeometryPB, trackId: 0, payload: encodeSplatPBlock(prevState, state, survivorPrev, deaths) });
          prevState = state;
          temporalFrames++;
          coded = true;
        }
      }
      if (!coded) {
        blocks.push({ type: BlockType.GeometryI, trackId: 0, payload: encodeSplatStateBlock(q) });
        prevState = q;
        intraFrames++;
      }
    }
    const startPts = BigInt(Math.round(start * usPerFrame));
    if (clip.audio) {
      const isLast = start + gopLength >= frames.length;
      const a0 = Math.round(start * usPerFrame), a1 = isLast ? Infinity : Math.round((start + member.length) * usPerFrame);
      const pk = packetsInWindow(clip.audio.packets, start === 0 ? -Infinity : a0, a1);
      if (pk.length) blocks.push({ type: BlockType.Audio, trackId: 2, payload: buildAudioBlock(pk, a0) });
    }
    chunks.push({ bytes: assembleChunk(startPts, member.length, gopBox, blocks), startPts, frameStart: start, frameCount: member.length });
  }
  return layoutFile(clip, chunks, globalBox!, bits, gopLength, shDegree, GeometryProfile.SplatIPB, FourCC.Splat, { temporalFrames, intraFrames, meanTrackError: 0 });
}

/** Lay out header + superblock + GOP index + track dir + texture blob + chunks (shared by both profiles). */
function layoutFile(clip: MuxClip, chunks: EncodedChunk[], globalBox: Aabb, bits: number, gopLength: number, shDegree: number,
  profile: GeometryProfile, geomFourcc: string, stats: Omit<MuxResult, "bytes">, extraGeomTracks: { trackId: number; tier: number }[] = []): MuxResult {
  const frameCount = chunks.reduce((s, c) => s + c.frameCount, 0);
  const usPerFrame = 1e6 / clip.fps;
  // Sections (superblock offset patched after layout).
  const { bytes: sb, texOffsetPos } = writeSuperblock(globalBox, bits, gopLength, shDegree, clip.meta ?? {}, clip.texture, clip.textureVideo);
  const trackDir = writeTrackDir(geomFourcc, clip.texture, clip.textureVideo, clip.audio, extraGeomTracks);
  const texBlob = clip.texture ? clip.texture.png : new Uint8Array(0);
  const gopIndexSize = 4 + chunks.length * (8 + 4 + 2 + 2 + 8 + 4);

  // Offsets.
  let offset = HEADER_SIZE;
  const superblockOffset = offset; offset += sb.length;
  const gopIndexOffset = offset; offset += gopIndexSize;
  const trackDirOffset = offset; offset += trackDir.length;
  const textureOffset = offset; offset += texBlob.length;
  const firstChunkOffset = offset;
  const chunkOffsets = chunks.map((c) => { const o = offset; offset += c.bytes.length; return o; });

  // GOP index with real chunk offsets.
  const gi = new ByteWriter(gopIndexSize);
  gi.u32(chunks.length);
  chunks.forEach((c, i) => {
    gi.u64(c.startPts).u32(c.frameStart).u16(c.frameCount).u16(0).u64(BigInt(chunkOffsets[i]!)).u32(c.bytes.length);
  });
  const gopIndexBytes = gi.finish();

  // Patch texture offset into the superblock.
  if (clip.texture) new DataView(sb.buffer, sb.byteOffset, sb.byteLength).setBigUint64(texOffsetPos, BigInt(textureOffset), true);

  const texCodec = clip.textureVideo
    ? (clip.textureVideo.fourcc === "AV01" ? TextureCodec.AV1 :
       clip.textureVideo.fourcc === "HVC1" ? TextureCodec.HEVC :
       clip.textureVideo.fourcc === "AVC1" ? TextureCodec.AVC :
       clip.textureVideo.fourcc === "AV02" ? TextureCodec.AV2 :
       TextureCodec.VP9)
    : TextureCodec.None;
  const flags = (clip.audio ? HeaderFlags.HasAudio : 0) | (extraGeomTracks.length ? HeaderFlags.HasTiers : 0);
  const header = writeHeader({
    fps: clip.fps, frameCount, durationUs: BigInt(Math.round(frameCount * usPerFrame)),
    superblockOffset, gopIndexOffset, trackDirOffset, firstChunkOffset, textureCodec: texCodec, profile,
    flags,
  });

  const out = new Uint8Array(offset);
  out.set(header, 0);
  out.set(sb, superblockOffset);
  out.set(gopIndexBytes, gopIndexOffset);
  out.set(trackDir, trackDirOffset);
  out.set(texBlob, textureOffset);
  chunks.forEach((c, i) => out.set(c.bytes, chunkOffsets[i]!));
  return { bytes: out, ...stats };
}

function unionBox(a: Aabb, b: Aabb): Aabb {
  return {
    min: [Math.min(a.min[0], b.min[0]), Math.min(a.min[1], b.min[1]), Math.min(a.min[2], b.min[2])],
    max: [Math.max(a.max[0], b.max[0]), Math.max(a.max[1], b.max[1]), Math.max(a.max[2], b.max[2])],
  };
}

function assembleChunk(startPts: bigint, frameCount: number, box: Aabb, blocks: { type: BlockType; trackId: number; payload: Uint8Array }[]): Uint8Array {
  const dirSize = blocks.length * (1 + 2 + 4 + 4);
  const headerSize = 4 + 8 + 2 + 2 + 12 + 12 + 2 + dirSize;
  const w = new ByteWriter(headerSize + blocks.reduce((s, b) => s + b.payload.length, 0));
  w.fourcc(CHUNK_MAGIC).u64(startPts).u16(frameCount).u16(0);
  w.f32x3(box.min).f32x3(box.max);
  w.u16(blocks.length);
  let payloadOffset = headerSize;
  for (const b of blocks) { w.u8(b.type).u16(b.trackId).u32(payloadOffset).u32(b.payload.length); payloadOffset += b.payload.length; }
  for (const b of blocks) w.bytes(b.payload);
  return w.finish();
}

/** Texture block payload (spec §11.6): frame_count u16, reserved u16, [size u32, flags u8]×N, datas. */
function buildTextureBlock(frames: { data: Uint8Array; isKey: boolean }[]): Uint8Array {
  const total = frames.reduce((s, f) => s + f.data.byteLength, 0);
  const w = new ByteWriter(4 + frames.length * 5 + total);
  w.u16(frames.length).u16(0);
  for (const f of frames) w.u32(f.data.byteLength).u8(f.isKey ? 1 : 0);
  for (const f of frames) w.bytes(f.data);
  return w.finish();
}

function textureFormat(texture?: { png: Uint8Array }, video?: MuxTextureVideo): TextureBlobFormat {
  if (video) {
    if (video.fourcc === "AV01") return TextureBlobFormat.VideoAV1;
    if (video.fourcc === "HVC1") return TextureBlobFormat.VideoHEVC;
    if (video.fourcc === "AVC1") return TextureBlobFormat.VideoAVC;
    if (video.fourcc === "AV02") return TextureBlobFormat.VideoAV2;
    return TextureBlobFormat.VideoVP9;
  }
  if (texture) return TextureBlobFormat.PNG;
  return TextureBlobFormat.None;
}

function writeSuperblock(box: Aabb, bits: number, gopLength: number, shDegree: number, meta: Record<string, string>, texture?: { png: Uint8Array; width: number; height: number }, video?: MuxTextureVideo): { bytes: Uint8Array; texOffsetPos: number } {
  const w = new ByteWriter(256);
  w.f32x3(box.min).f32x3(box.max);
  // quant_bits_pos, quant_bits_uv, normal_encoding (1 = oct16), sh_degree (splat profile; spec §11.3)
  // UVs are written at 16 bits by quantizeUVs (core quant.ts); the field used to claim 14.
  w.u8(bits).u8(16).u8(1).u8(shDegree & 0xff);
  w.u16(gopLength);
  const texOffsetPos = w.pos;
  w.u64(0n);                                 // texture_offset (patched after layout; 0 for video/none)
  w.u32(texture ? texture.png.byteLength : 0);
  w.u8(textureFormat(texture, video)).u8(0);
  w.u16(video?.width ?? texture?.width ?? 0).u16(video?.height ?? texture?.height ?? 0);
  const entries = Object.entries(meta);
  w.u16(entries.length);
  for (const [k, v] of entries) w.str(k).str(v);
  return { bytes: w.finish(), texOffsetPos };
}

function writeTrackDir(geomFourcc: string, texture?: { png: Uint8Array }, video?: MuxTextureVideo, audio?: AudioTrackData, extraGeomTracks: { trackId: number; tier: number }[] = []): Uint8Array {
  const hasTex = !!(texture || video);
  const w = new ByteWriter(128 + extraGeomTracks.length * 16);
  w.u16(1 + extraGeomTracks.length + (hasTex ? 1 : 0) + (audio ? 1 : 0));
  w.u16(0).u8(TrackType.Geometry).fourcc(geomFourcc).u8(0).u16(0);
  for (const gt of extraGeomTracks) w.u16(gt.trackId).u8(TrackType.Geometry).fourcc(geomFourcc).u8(gt.tier & 0xff).u16(0);
  if (hasTex) {
    const fourcc = video ? video.fourcc : FourCC.PNGAtlas;
    w.u16(1).u8(TrackType.TextureColor).fourcc(fourcc).u8(0).u16(0);
  }
  // Audio rides as track 2 even without a texture track: block dir entries name their track id.
  if (audio) w.u16(2).u8(TrackType.Audio).fourcc(FourCC.Opus).u8(0).u16(audio.codecConfig.byteLength).bytes(audio.codecConfig);
  return w.finish();
}

interface HeaderFields {
  fps: number; frameCount: number; durationUs: bigint;
  superblockOffset: number; gopIndexOffset: number; trackDirOffset: number; firstChunkOffset: number;
  textureCodec: TextureCodec;
  profile: GeometryProfile;
  flags: number;
}

function writeHeader(f: HeaderFields): Uint8Array {
  const buf = new Uint8Array(HEADER_SIZE);
  const dv = new DataView(buf.buffer);
  buf.set(MAGIC_BYTES, H.magic);
  buf[H.versionMajor] = VERSION_MAJOR;
  buf[H.versionMinor] = f.profile === GeometryProfile.VoxelVolume ? 3 : VERSION_MINOR;
  dv.setUint16(H.headerFlags, f.flags & 0xffff, true);
  buf[H.geometryProfile] = f.profile;
  buf[H.textureCodec] = f.textureCodec; // None for still-atlas (§7.7) or no texture; VP9/AV1 for video (§7.1)
  buf[H.intraCodec] = IntraCodec.Meshopt;
  buf[H.entropyCodec] = EntropyCodec.None;
  dv.setFloat32(H.fps, f.fps, true);
  dv.setUint32(H.frameCount, f.frameCount, true);
  dv.setBigUint64(H.durationUs, f.durationUs, true);
  dv.setBigUint64(H.superblockOffset, BigInt(f.superblockOffset), true);
  dv.setBigUint64(H.gopIndexOffset, BigInt(f.gopIndexOffset), true);
  dv.setBigUint64(H.trackDirOffset, BigInt(f.trackDirOffset), true);
  dv.setBigUint64(H.firstChunkOffset, BigInt(f.firstChunkOffset), true);
  dv.setUint32(H.headerCrc32, crc32(buf, 0, H.headerCrc32), true);
  return buf;
}
