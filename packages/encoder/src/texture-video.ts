/**
 * Texture-video encoder (spec §7.1): the atlas PNG sequence → one closed video GOP per
 * geometry GOP, via ffmpeg (VP9 or AV1), split into per-frame coded chunks the runtime
 * feeds to WebCodecs `VideoDecoder`. This is the "one video, not thousands of images"
 * path that makes hardware texture decode possible.
 *
 * We encode each GOP separately so every GOP starts with a keyframe and is independently
 * decodable (matches spec §11.6 "one closed video GOP" per chunk) and seek stays cheap.
 */
import { execFile } from "node:child_process";
import { readFile, rm, mkdtemp } from "node:fs/promises";
import { existsSync } from "node:fs";
import { cpus, tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { parseIvf } from "./ivf.js";

const run = promisify(execFile);

export type TexCodec = "vp9" | "av1";
export type HwAccelMode = "none" | "auto" | "nvenc" | "qsv" | "amf" | "videotoolbox";

export interface TextureFrame { data: Uint8Array; isKey: boolean; }
export interface TextureGop { frames: TextureFrame[]; }
export interface TextureVideo {
  codec: TexCodec;
  fourcc: string;   // container FourCC: VP09 / AV01
  width: number;
  height: number;
  gops: TextureGop[];
}

export interface EncodeTextureOptions {
  /** directory holding the atlas frames */
  dir: string;
  /** printf pattern, e.g. "atlas-f%05d.png" */
  pattern: string;
  /** 1-based file index of the first frame */
  startNumber: number;
  frameCount: number;
  gopLength: number;
  fps: number;
  codec?: TexCodec;   // default vp9
  size?: number;      // square output edge, default 1024
  crf?: number;       // default 32
  /**
   * Absolute (0-based, clip-wide) frame indices where the SOURCE atlas was repacked (Task J fix
   * 2: 4DViews captures repack the UV atlas at irregular topology-reset frames — measured ~73% of
   * atlas pixels change at a repack, 17x a normal inter-frame delta — and our fixed 30-frame GOP
   * texture segmentation was inter-predicting straight across those repacks, the dominant
   * warp/crack artifact). Every one of these frames is forced to a REAL codec keyframe so no
   * repack is ever inter-predicted. Optional/additive: omit or pass an empty set and encoding is
   * unchanged (one keyframe per GOP, at the GOP start, exactly as before).
   */
  repackFrames?: ReadonlySet<number>;
  /** Number of GOP ffmpeg processes to run concurrently (default: min(4, max(1, floor(cores/2)))). */
  concurrency?: number;
  /** Optional hardware encoder preference for AV1 (falls back cleanly to libsvtav1 when unavailable). Default "none". */
  hwaccel?: HwAccelMode;
}

let cachedEncoders: Set<string> | null = null;
/** Probe ffmpeg's compiled video encoders once and cache the set. */
export async function probeFfmpegEncoders(): Promise<Set<string>> {
  if (cachedEncoders) return cachedEncoders;
  try {
    const { stdout } = await run(ffmpegPath(), ["-hide_banner", "-encoders"], { maxBuffer: 1 << 22 });
    const out = new Set<string>();
    for (const line of stdout.split(/\r?\n/)) {
      const m = /^\s*[A-Z.]{6}\s+([a-z0-9_]+)\s/.exec(line);
      if (m) out.add(m[1]!);
    }
    cachedEncoders = out;
    return out;
  } catch {
    cachedEncoders = new Set();
    return cachedEncoders;
  }
}

/** Pick ffmpeg encoder flags for the requested codec + optional hardware acceleration. */
export async function videoCodecArgs(codec: TexCodec, crf: number, gopLength: number, hwaccel: HwAccelMode = "none"): Promise<string[]> {
  if (codec === "av1" && hwaccel !== "none") {
    const encs = await probeFfmpegEncoders();
    const order: [HwAccelMode, string, string[]][] = [
      ["nvenc", "av1_nvenc", ["-c:v", "av1_nvenc", "-rc", "constqp", "-qp", String(crf), "-preset", "p4", "-g", String(gopLength)]],
      ["qsv", "av1_qsv", ["-c:v", "av1_qsv", "-global_quality", String(crf), "-g", String(gopLength)]],
      ["amf", "av1_amf", ["-c:v", "av1_amf", "-qp_i", String(crf), "-qp_p", String(crf), "-g", String(gopLength)]],
    ];
    for (const [mode, name, args] of order) {
      if ((hwaccel === "auto" || hwaccel === mode) && encs.has(name)) return args;
    }
  }
  return codec === "av1"
    ? ["-c:v", "libsvtav1", "-crf", String(crf), "-preset", "8", "-g", String(gopLength)]
    : ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", String(crf), "-g", String(gopLength), "-deadline", "good", "-cpu-used", "4"];
}

/** Exported for texel-copy.ts (frame-copy op, texel half): reuses the same ffmpeg discovery
 *  rather than forking it — that module also shells out to ffmpeg (PNG decode; no PNG decoder
 *  lives in this repo, and ffmpeg is already a hard dependency of texture encoding). */
export function ffmpegPath(): string {
  const fromEnv = process.env.FFMPEG || process.env.FFMPEG_PATH;
  if (fromEnv && existsSync(fromEnv)) return fromEnv;
  for (const c of ["C:\\FFmpeg\\bin\\ffmpeg.exe", "/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/opt/homebrew/bin/ffmpeg"]) {
    if (existsSync(c)) return c;
  }
  return "ffmpeg"; // rely on PATH
}

export async function ffmpegAvailable(): Promise<boolean> {
  try { await run(ffmpegPath(), ["-hide_banner", "-version"]); return true; } catch { return false; }
}

/**
 * VP9 uncompressed-header keyframe test (spec 6.2, profile 0/1/2 — our encode is always 8-bit
 * 4:2:0, i.e. profile 0, so the 1-bit "reserved_zero" that only exists for profile 3 is handled
 * but never hit in practice). Reads bits MSB-first from byte 0: frame_marker(2) must be 0b10,
 * then profile_low_bit, profile_high_bit, [reserved_zero if profile==3], show_existing_frame,
 * frame_type (0 = KEY_FRAME). Used to VERIFY forced keyframes actually landed in the bitstream
 * (Task J fix 2 validation) rather than trusting the ffmpeg request blindly.
 */
export function vp9FrameIsKey(data: Uint8Array): boolean {
  if (data.length < 1) return false;
  const b0 = data[0]!;
  const bitAt = (idx: number) => (b0 >> (7 - idx)) & 1;
  const frameMarker = (bitAt(0) << 1) | bitAt(1);
  if (frameMarker !== 2) return false; // not a valid VP9 frame marker
  const profile = (bitAt(3) << 1) | bitAt(2);
  let idx = 4;
  if (profile === 3) idx += 1; // reserved_zero
  const showExisting = bitAt(idx); idx += 1;
  if (showExisting) return false; // repeat-frame packet, not a new coded frame
  const frameType = bitAt(idx);
  return frameType === 0;
}

export async function encodeTextureVideo(opts: EncodeTextureOptions): Promise<TextureVideo> {
  const codec = opts.codec ?? "vp9";
  const size = opts.size ?? 1024;
  const crf = opts.crf ?? 32;
  const hwaccel = opts.hwaccel ?? "none";
  const ff = ffmpegPath();
  const work = await mkdtemp(join(tmpdir(), "ares-tex-"));
  let width = size, height = size;
  const fourcc = codec === "av1" ? "AV01" : "VP09";
  const repack = opts.repackFrames;

  const jobs: { idx: number; start: number; n: number }[] = [];
  for (let start = 0, idx = 0; start < opts.frameCount; start += opts.gopLength, idx++) {
    jobs.push({ idx, start, n: Math.min(opts.gopLength, opts.frameCount - start) });
  }
  const gops: TextureGop[] = new Array(jobs.length);
  const swCodecArgs = await videoCodecArgs(codec, crf, opts.gopLength, "none");
  let activeCodecArgs = hwaccel !== "none" ? await videoCodecArgs(codec, crf, opts.gopLength, hwaccel) : swCodecArgs;
  const workers = Math.max(1, Math.min(jobs.length || 1, opts.concurrency ?? Math.min(4, Math.max(1, Math.floor(cpus().length / 2)))));

  const runJob = async (job: { idx: number; start: number; n: number }) => {
    const ivfPath = join(work, `gop${job.start}.ivf`);
    const localForced: number[] = [];
    if (repack) for (let f = job.start + 1; f < job.start + job.n; f++) if (repack.has(f)) localForced.push(f - job.start);
    const buildArgs = (cArgs: string[]) => [
      "-y", "-hide_banner", "-loglevel", "error",
      "-framerate", String(opts.fps),
      "-start_number", String(opts.startNumber + job.start),
      "-i", join(opts.dir, opts.pattern),
      "-frames:v", String(job.n),
      "-vf", `scale=${size}:${size}:flags=lanczos`,
      "-pix_fmt", "yuv420p",
      ...cArgs,
      ...(localForced.length ? ["-force_key_frames", "expr:" + localForced.map((k) => `eq(n,${k})`).join("+")] : []),
      "-f", "ivf", ivfPath,
    ];
    try {
      await run(ff, buildArgs(activeCodecArgs), { maxBuffer: 1 << 28 });
    } catch (e) {
      // If hardware encode failed (e.g. driver/session limit), fall back cleanly to software codec.
      if (activeCodecArgs !== swCodecArgs) {
        activeCodecArgs = swCodecArgs;
        await run(ff, buildArgs(swCodecArgs), { maxBuffer: 1 << 28 });
      } else {
        throw e;
      }
    }
    const ivf = parseIvf(new Uint8Array(await readFile(ivfPath)));
    width = ivf.width; height = ivf.height;
    const forcedSet = new Set(localForced);
    gops[job.idx] = {
      frames: ivf.frames.map((f, i) => ({
        data: f.data,
        isKey: i === 0 || (codec === "vp9" ? vp9FrameIsKey(f.data) : forcedSet.has(i)),
      })),
    };
    await rm(ivfPath, { force: true });
  };

  try {
    let cursor = 0;
    await Promise.all(Array.from({ length: workers }, async () => {
      while (cursor < jobs.length) {
        const job = jobs[cursor++]!;
        await runJob(job);
      }
    }));
  } finally {
    await rm(work, { recursive: true, force: true });
  }

  return { codec, fourcc, width, height, gops };
}

/** Detect the printf pattern + start index from a sorted atlas filename list. */
export function detectPattern(files: string[]): { pattern: string; startNumber: number } | null {
  const first = files[0];
  if (!first) return null;
  const m = first.match(/^(.*?)(\d+)(\.[A-Za-z0-9]+)$/);
  if (!m) return null;
  const [, prefix, digits, ext] = m;
  return { pattern: `${prefix}%0${digits!.length}d${ext}`, startNumber: parseInt(digits!, 10) };
}
