/** ARES demuxer — parses the container header, superblock, GOP index, track dir, and chunks. Spec §11. */
import { H, HEADER_SIZE, MAGIC_BYTES, crc32, BlockType, TrackType, HeaderFlags, GeometryProfile, FourCC } from "./format.js";
import type { AresHeader } from "./types.js";
import { ByteReader, AresParseError } from "./bytes.js";
import {
  Superblock, GopEntry, Track, ChunkHeader, TextureBlobFormat, TextureFrameRef, AudioPacketRef,
  parseSuperblock, parseGopIndex, parseTrackDir, parseChunkHeader, parseTextureBlock, parseAudioBlock, gopForPts,
} from "./container.js";

export { AresParseError };

export interface AresFile {
  buf: Uint8Array;
  header: AresHeader;
  superblock: Superblock;
  gopIndex: GopEntry[];
  tracks: Track[];
}

export interface TextureAtlas {
  bytes: Uint8Array;
  format: TextureBlobFormat;
  width: number;
  height: number;
}

const VALID_GEOM_FOURCC: Partial<Record<GeometryProfile, readonly string[]>> = {
  [GeometryProfile.MeshIPB]: [FourCC.Meshopt, FourCC.Draco],
  [GeometryProfile.SplatIPB]: [FourCC.Splat],
  [GeometryProfile.VoxelVolume]: [FourCC.Voxel],
};

function validateGeometryTrack(profile: GeometryProfile, tracks: Track[]): void {
  const expected = VALID_GEOM_FOURCC[profile];
  if (!expected) return;
  const geomTracks = tracks.filter((t) => t.trackType === TrackType.Geometry);
  if (!geomTracks.length) return;
  for (const t of geomTracks) {
    if (!expected.includes(t.codecFourcc)) {
      throw new AresParseError(`geometry track ${t.trackId} FourCC "${t.codecFourcc}" does not match geometryProfile ${profile}`);
    }
  }
}

export class Demuxer {
  /** Parse and validate the fixed 64-byte header. Treats all input as untrusted (N6). */
  static parseHeader(buf: Uint8Array): AresHeader {
    if (buf.length < HEADER_SIZE) throw new AresParseError("buffer shorter than header");
    for (let i = 0; i < 4; i++)
      if (buf[i] !== MAGIC_BYTES[i]) throw new AresParseError("bad magic (not an .ares file)");

    const crc = crc32(buf, 0, H.headerCrc32);
    const dv = new DataView(buf.buffer, buf.byteOffset, HEADER_SIZE);
    const stored = dv.getUint32(H.headerCrc32, true);
    if (stored !== 0 && stored !== crc) throw new AresParseError("header CRC mismatch");
    if (buf[H.versionMajor]! > 0) throw new AresParseError(`unsupported version_major ${buf[H.versionMajor]}`);

    return {
      versionMajor: buf[H.versionMajor]!,
      versionMinor: buf[H.versionMinor]!,
      headerFlags: dv.getUint16(H.headerFlags, true),
      geometryProfile: buf[H.geometryProfile]!,
      textureCodec: buf[H.textureCodec]!,
      intraCodec: buf[H.intraCodec]!,
      entropyCodec: buf[H.entropyCodec]!,
      fps: dv.getFloat32(H.fps, true),
      frameCount: dv.getUint32(H.frameCount, true),
      durationUs: dv.getBigUint64(H.durationUs, true),
      superblockOffset: dv.getBigUint64(H.superblockOffset, true),
      gopIndexOffset: dv.getBigUint64(H.gopIndexOffset, true),
      trackDirOffset: dv.getBigUint64(H.trackDirOffset, true),
      firstChunkOffset: dv.getBigUint64(H.firstChunkOffset, true),
      headerCrc32: stored,
    };
  }

  /** Parse header, superblock, GOP index, and track directory from a file prefix or full buffer. */
  static parseSkeleton(buf: Uint8Array): AresFile {
    const header = Demuxer.parseHeader(buf);
    const inBounds = (o: bigint) => o > 0n && o < BigInt(buf.byteLength);
    if (!inBounds(header.superblockOffset)) throw new AresParseError("bad superblock offset");
    const superblock = parseSuperblock(buf, Number(header.superblockOffset));
    const gopIndex = inBounds(header.gopIndexOffset) ? parseGopIndex(buf, Number(header.gopIndexOffset)) : [];
    const tracks = inBounds(header.trackDirOffset) ? parseTrackDir(buf, Number(header.trackDirOffset)) : [];
    validateGeometryTrack(header.geometryProfile, tracks);
    return { buf, header, superblock, gopIndex, tracks };
  }

  /** Parse the whole container into an in-memory descriptor. */
  static parse(buf: Uint8Array): AresFile {
    return Demuxer.parseSkeleton(buf);
  }

  static gopForPts(index: GopEntry[], ptsUs: bigint): GopEntry | null {
    return gopForPts(index, ptsUs);
  }

  /** Geometry tracks declared in the track directory, sorted ascending by tier (tier 0 = full quality). */
  static geometryTracks(file: AresFile): Track[] {
    return file.tracks
      .filter((t) => t.trackType === TrackType.Geometry)
      .sort((a, b) => a.tier - b.tier || a.trackId - b.trackId);
  }

  /** Parse a standalone chunk buffer (e.g. from an HTTP Range fetch) as if it sat at `fileOffset = 0`. */
  static chunkFromBytes(chunkBuf: Uint8Array): ChunkHeader {
    return parseChunkHeader(chunkBuf, 0);
  }

  /** Parse a chunk's header + block directory. */
  static chunkAt(file: AresFile, gop: GopEntry): ChunkHeader {
    const off = Number(gop.byteOffset);
    if (off <= 0 || off + gop.byteLength > file.buf.byteLength) throw new AresParseError("chunk out of bounds");
    return parseChunkHeader(file.buf, off);
  }

  /**
   * Geometry blocks `{type, data}` for a chunk in frame order (spec §11.6.1/§11.6.2).
   * When a container carries multiple LOD tiers (`HeaderFlags.HasTiers` or multiple geometry tracks),
   * pass `trackId` to select a specific tier (defaults to tier 0's trackId).
   */
  static geometryBlocks(file: AresFile, chunk: ChunkHeader, trackId?: number, chunkBuf?: Uint8Array): { type: BlockType; data: Uint8Array }[] {
    const src = chunkBuf ?? file.buf;
    const base = chunkBuf ? 0 : chunk.fileOffset;
    const geomTracks = Demuxer.geometryTracks(file);
    const wantTrack = trackId !== undefined
      ? trackId
      : (geomTracks.length > 1 ? geomTracks[0]!.trackId : undefined);
    const out: { type: BlockType; data: Uint8Array }[] = [];
    for (const b of chunk.blocks) {
      if (b.type !== BlockType.GeometryI && b.type !== BlockType.GeometryPB) continue;
      if (wantTrack !== undefined && b.trackId !== wantTrack) continue;
      const start = base + b.offset;
      if (start < 0 || start + b.length > src.byteLength) throw new AresParseError("block out of bounds");
      out.push({ type: b.type, data: src.subarray(start, start + b.length) });
    }
    return out;
  }

  /** Video-texture-track info (spec §7.1), or null if the file has no video texture. */
  static textureVideo(file: AresFile): { format: TextureBlobFormat; fourcc: string; width: number; height: number } | null {
    const fmt = file.superblock.texture.format;
    if (
      fmt !== TextureBlobFormat.VideoVP9 &&
      fmt !== TextureBlobFormat.VideoAV1 &&
      fmt !== TextureBlobFormat.VideoHEVC &&
      fmt !== TextureBlobFormat.VideoAVC &&
      fmt !== TextureBlobFormat.VideoAV2
    ) return null;
    const track = file.tracks.find((t) => t.trackType === TrackType.TextureColor);
    const fallbackFourcc =
      fmt === TextureBlobFormat.VideoAV1 ? FourCC.AV1 :
      fmt === TextureBlobFormat.VideoHEVC ? FourCC.HEVC :
      fmt === TextureBlobFormat.VideoAVC ? FourCC.AVC :
      fmt === TextureBlobFormat.VideoAV2 ? FourCC.AV2 :
      FourCC.VP9;
    return { format: fmt, fourcc: track?.codecFourcc ?? fallbackFourcc, width: file.superblock.texture.width, height: file.superblock.texture.height };
  }

  /** Coded texture-video frames carried by a chunk's texture block (spec §11.6). */
  static textureFrames(file: AresFile, chunk: ChunkHeader, frameStart?: number, chunkBuf?: Uint8Array): TextureFrameRef[] {
    const src = chunkBuf ?? file.buf;
    const base = chunkBuf ? 0 : chunk.fileOffset;
    for (const b of chunk.blocks) {
      if (b.type !== BlockType.TextureColor) continue;
      const start = base + b.offset;
      if (start < 0 || start + b.length > src.byteLength) throw new AresParseError("texture block out of bounds");
      const fs = frameStart ?? gopForPts(file.gopIndex, chunk.ptsStartUs)?.frameStart ?? 0;
      return parseTextureBlock(src.subarray(start, start + b.length), fs);
    }
    return [];
  }

  /** The audio track (spec §11.5 `OPUS`), or null when the file carries none. codecConfig = OpusHead. */
  static audioTrack(file: AresFile): { trackId: number; fourcc: string; codecConfig: Uint8Array; sampleRate: number; channels: number } | null {
    if (!(file.header.headerFlags & HeaderFlags.HasAudio)) return null;
    const t = file.tracks.find((x) => x.trackType === TrackType.Audio);
    if (!t) return null;
    const cfg = t.codecConfig;
    const channels = cfg.length >= 19 ? cfg[9]! : 2;
    return { trackId: t.trackId, fourcc: t.codecFourcc, codecConfig: cfg, sampleRate: 48000, channels: channels || 2 };
  }

  /** Timed Opus packets carried by a chunk's audio block (spec §11.6). */
  static audioPackets(file: AresFile, chunk: ChunkHeader, chunkBuf?: Uint8Array): AudioPacketRef[] {
    const src = chunkBuf ?? file.buf;
    const base = chunkBuf ? 0 : chunk.fileOffset;
    for (const b of chunk.blocks) {
      if (b.type !== BlockType.Audio) continue;
      const start = base + b.offset;
      if (start < 0 || start + b.length > src.byteLength) throw new AresParseError("audio block out of bounds");
      return parseAudioBlock(src.subarray(start, start + b.length), Number(chunk.ptsStartUs));
    }
    return [];
  }

  /** The static texture atlas (spec §7.7 poster / near-static), or null if absent. */
  static textureAtlas(file: AresFile): TextureAtlas | null {
    const t = file.superblock.texture;
    if (t.format !== TextureBlobFormat.PNG || t.length === 0) return null;
    const off = Number(t.offset);
    if (off <= 0 || off + t.length > file.buf.byteLength) throw new AresParseError("texture blob out of bounds");
    const r = new ByteReader(file.buf, off);
    return { bytes: r.bytes(t.length).slice(), format: t.format, width: t.width, height: t.height };
  }
}
