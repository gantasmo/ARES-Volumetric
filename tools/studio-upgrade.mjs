#!/usr/bin/env node
/**
 * ARES Tier 2 PC Studio Upgrade & Edit-Bake Server (port 8766).
 *
 * Allows the standalone Meta Quest 3 app (ARES-Quest) to offload heavy volumetric
 * upgrades and non-destructive 3D edit bakes to the local PC GPU over USB (`adb reverse tcp:8766 tcp:8766`)
 * or LAN/Tailscale:
 *
 *   GET  /studio/health                   PC GPU + SAM 3 / MoGe-2 / SAM 3D Body / DA-V2 readiness
 *   POST /studio/upload?name=&mode=&subject=
 *        Body: [optional X-Ares-Edits-Length bytes of UTF-8 .edits.json][raw .ares bytes]
 *        Modes:
 *          - bake        Apply Quest-authored aresEdits:1 (.edits.json) via @ares/encoder CLI
 *          - enhance     Demux Quest video -> SAM 3 (optional) + Depth-Anything-V2-Large / VDA -> LDI sheets .ares
 *          - volumetric  Full SAM 3 + MoGe-2 metric/normals + SAM 3D Body (DINOv3) hybrid 360° rebuild
 *   GET  /studio/jobs/:id                 Live job status { stage, percent, message, done, error, resultUrl }
 *   GET  /studio/jobs/:id/result.ares     Download finished studio-upgraded .ares back to Quest 3
 *
 * Usage:
 *   npm run studio:server -- --port 8766 --host 0.0.0.0
 */
import http from "node:http";
import os from "node:os";
import { createReadStream, existsSync } from "node:fs";
import { mkdir, readFile, stat, writeFile } from "node:fs/promises";
import { spawn } from "node:child_process";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { Demuxer, decodeGeometryBlock, decodePFrameBlock, meshoptReady } from "../packages/core/dist/index.js";
import { findFfmpeg, paths as installPaths } from "./installer.mjs";

const ROOT = dirname(dirname(fileURLToPath(import.meta.url)));
const DEFAULT_PORT = 8766;
const SAM_PORT = Number(process.env.ARES_SAM_PORT || 7263);
const SAM_BASE = `http://127.0.0.1:${SAM_PORT}`;
const MAX_UPLOAD_BYTES = 160 * 1024 * 1024;
const SAFE_NAME = /^[a-zA-Z0-9._-]+$/;

const jobs = new Map();
let samProc = null;
let hmrWorker = null;
let hmrReadyInfo = null;
let hmrQueue = Promise.resolve();

function findInstantHmrDir() {
  const env = process.env.INSTANTHMR_DIR;
  if (env && existsSync(join(env, "instanthmr-nano.onnx"))) return env;
  const candidates = [
    join(ROOT, "models", "instanthmr"),
    join(dirname(ROOT), "SA3_onDevice", "dist", "vision-models", "instanthmr"),
  ];
  for (const c of candidates) {
    if (existsSync(join(c, "instanthmr-nano.onnx")) && existsSync(join(c, "mhr-body.onnx"))) return c;
  }
  return null;
}

function sendJson(res, status, obj) {
  const body = Buffer.from(JSON.stringify(obj), "utf8");
  res.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": body.byteLength,
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, HEAD, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, X-Ares-Edits-Length, X-Ares-Poses-Length, X-Ares-BackRefs-Length, X-Ares-Mode, X-Ares-Subject",
    "Cache-Control": "no-store",
  });
  res.end(body);
}

function readBody(req, maxBytes) {
  return new Promise((resolveBody, rejectBody) => {
    const chunks = [];
    let total = 0;
    req.on("data", (c) => {
      total += c.length;
      if (total > maxBytes) {
        req.destroy();
        rejectBody(Object.assign(new Error(`upload exceeds ${maxBytes} bytes`), { status: 413 }));
        return;
      }
      chunks.push(c);
    });
    req.on("end", () => resolveBody(Buffer.concat(chunks, total)));
    req.on("error", rejectBody);
  });
}

function runChild(exe, args, opts = {}) {
  return new Promise((resolveRun, rejectRun) => {
    const child = spawn(exe, args, { windowsHide: true, ...opts });
    let stdout = "";
    let stderr = "";
    child.stdout?.on("data", (d) => {
      const s = d.toString("utf8");
      stdout += s;
      if (opts.onLine) for (const line of s.split(/\r?\n/)) if (line.trim()) opts.onLine(line.trim());
    });
    child.stderr?.on("data", (d) => {
      const s = d.toString("utf8");
      stderr += s;
      if (opts.onLine) for (const line of s.split(/\r?\n/)) if (line.trim()) opts.onLine(line.trim());
    });
    child.on("error", rejectRun);
    child.on("close", (code) => {
      if (code === 0) resolveRun({ stdout, stderr });
      else rejectRun(new Error(`${exe} exited ${code}: ${(stderr || stdout).slice(-500)}`));
    });
  });
}

function localLanIps() {
  const out = [];
  const ifaces = os.networkInterfaces();
  for (const list of Object.values(ifaces)) {
    for (const addr of list || []) {
      if (addr.family === "IPv4" && !addr.internal) out.push(addr.address);
    }
  }
  return out;
}

function detectCachedModels() {
  const hub = process.env.HUGGINGFACE_HUB_CACHE ||
    (process.env.HF_HOME ? join(process.env.HF_HOME, "hub") : join(os.homedir(), ".cache", "huggingface", "hub"));
  const hasHub = (id) => existsSync(join(hub, "models--" + id.replace("/", "--")));
  const vdaModelsDir = join(ROOT, "tools", "sam-service", "models");
  return {
    sam3: hasHub("facebook/sam3") || existsSync(join(ROOT, "sam3")),
    moge2: hasHub("Ruicheng/moge-2-vitl-normal"),
    sam3dBody: hasHub("jetjodh/sam-3d-body-dinov3") || hasHub("facebook/sam-3d-body-dinov3"),
    dinov3: hasHub("timm/vit_small_patch16_dinov3.lvd1689m"),
    depthAnythingV2Large: hasHub("depth-anything/Depth-Anything-V2-Large-hf"),
    depthAnythingV2Metric: hasHub("depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf"),
    vdaLarge: existsSync(join(vdaModelsDir, "video_depth_anything_vitl.pth")),
    instantHmr: !!findInstantHmrDir(),
  };
}

function ensureInstantHmrWorker() {
  if (hmrWorker && hmrWorker.exitCode === null && hmrReadyInfo?.ready) return Promise.resolve(hmrWorker);
  const P = installPaths(ROOT);
  const py = existsSync(P.envPy) ? P.envPy : "python";
  const script = join(ROOT, "tools", "instanthmr-worker.py");
  return new Promise((resolveW, rejectW) => {
    const child = spawn(py, [script], { cwd: ROOT, windowsHide: true, stdio: ["pipe", "pipe", "pipe"] });
    let buf = "";
    let settled = false;
    child.pending = null;
    child.stdout.on("data", (d) => {
      buf += d.toString("utf8");
      let idx;
      while ((idx = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 1);
        if (!line) continue;
        let msg;
        try { msg = JSON.parse(line); } catch { continue; }
        if (!settled) {
          settled = true;
          if (msg.ready) {
            hmrWorker = child;
            hmrReadyInfo = msg;
            resolveW(child);
          } else {
            child.kill();
            rejectW(new Error(msg.error || "InstantHMR worker failed to start"));
          }
        } else if (child.pending) {
          const p = child.pending;
          child.pending = null;
          p.resolve(msg);
        }
      }
    });
    child.on("error", (err) => {
      if (!settled) { settled = true; rejectW(err); }
      if (child.pending) { child.pending.reject(err); child.pending = null; }
      if (hmrWorker === child) hmrWorker = null;
    });
    child.on("close", (code) => {
      const err = new Error(`InstantHMR worker exited (${code})`);
      if (!settled) { settled = true; rejectW(err); }
      if (child.pending) { child.pending.reject(err); child.pending = null; }
      if (hmrWorker === child) hmrWorker = null;
    });
  });
}

function runInstantHmrFrame(jpgBuf, focal) {
  const next = hmrQueue.then(async () => {
    const w = await ensureInstantHmrWorker();
    return new Promise((resolveReq, rejectReq) => {
      w.pending = { resolve: resolveReq, reject: rejectReq };
      w.stdin.write(JSON.stringify({ jpg_b64: jpgBuf.toString("base64"), focal }) + "\n");
    });
  });
  hmrQueue = next.catch(() => {});
  return next;
}

async function fetchJson(url, opts = {}) {
  const r = await fetch(url, opts);
  const text = await r.text();
  let data = null;
  try { data = JSON.parse(text); } catch { /* non-json */ }
  if (!r.ok) {
    const msg = data?.detail || data?.error || text.slice(0, 300) || `HTTP ${r.status}`;
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return data;
}

async function ensureSamService(onProgress) {
  try {
    const h = await fetchJson(`${SAM_BASE}/health`);
    if (h) return h;
  } catch { /* not running yet */ }

  const P = installPaths(ROOT);
  const py = existsSync(P.envPy) ? P.envPy : "python";
  if (!samProc || samProc.exitCode !== null) {
    onProgress?.("Starting local SAM 3 / MoGe-2 GPU service…", 10);
    samProc = spawn(py, ["-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", String(SAM_PORT)], {
      cwd: P.svc,
      windowsHide: true,
      stdio: "ignore",
    });
  }

  for (let i = 0; i < 45; i++) {
    await new Promise((r) => setTimeout(r, 1000));
    try {
      const h = await fetchJson(`${SAM_BASE}/health`);
      if (h) return h;
    } catch { /* booting */ }
  }
  throw new Error("Local sam-service did not become ready on port " + SAM_PORT);
}

/**
 * Demux an uploaded Quest .ares file into:
 *  - videoMp4 (if it has a coded video texture track — HEVC/AVC/VP9/AV1)
 *  - frameObjDir (per-frame OBJ + atlas PNGs, for edit baking)
 */
async function extractAresVideo(aresPath, jobDir, ffExe) {
  const raw = new Uint8Array(await readFile(aresPath));
  const f = Demuxer.parse(raw);
  const vid = Demuxer.textureVideo(f);
  if (!vid) return { file: f, videoMp4: null };

  const extMap = { HVC1: "hevc", AVC1: "h264", VP09: "ivf", AV01: "ivf" };
  const inFmtMap = { HVC1: "hevc", AVC1: "h264" };
  const packets = [];
  for (const gop of f.gopIndex) {
    const chunk = Demuxer.chunkAt(f, gop);
    const frames = Demuxer.textureFrames(f, chunk);
    for (const fr of frames) packets.push(Buffer.from(fr.data));
  }
  if (packets.length === 0) return { file: f, videoMp4: null };

  const rawStreamPath = join(jobDir, `raw-texture.${extMap[vid.fourcc] || "bin"}`);
  await writeFile(rawStreamPath, Buffer.concat(packets));

  const videoMp4 = join(jobDir, "source.mp4");
  const fps = Math.max(1, Math.min(60, Math.round(f.header.fps || 15)));
  const isSplitSceneMem = f.superblock?.meta?.["capture.sceneMemory"] === "split-1280x832" && vid.height >= 832;
  const ffArgs = ["-y", "-hide_banner", "-loglevel", "error"];
  if (inFmtMap[vid.fourcc]) ffArgs.push("-f", inFmtMap[vid.fourcc]);
  ffArgs.push("-r", String(fps), "-i", rawStreamPath);
  // Crop out the bottom 128px persistent scene-memory atlas strip before running GPU neural depth / SAM 3!
  if (isSplitSceneMem) ffArgs.push("-vf", `crop=${vid.width}:704:0:0`);
  ffArgs.push("-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", videoMp4);
  await runChild(ffExe, ffArgs);
  return { file: f, videoMp4, fps, width: vid.width, height: isSplitSceneMem ? 704 : vid.height };
}

async function extractAresFramesToObjDir(aresPath, framesDir, ffExe) {
  await mkdir(framesDir, { recursive: true });
  await meshoptReady();
  const raw = new Uint8Array(await readFile(aresPath));
  const f = Demuxer.parse(raw);
  const atlas = Demuxer.textureAtlas(f);
  const vid = Demuxer.textureVideo(f);

  // Decode video frames to PNGs if video-textured, else reuse static PNG atlas.
  if (vid) {
    const { videoMp4 } = await extractAresVideo(aresPath, dirname(framesDir), ffExe);
    if (videoMp4) {
      await runChild(ffExe, [
        "-y", "-hide_banner", "-loglevel", "error",
        "-i", videoMp4, "-start_number", "0",
        join(framesDir, "atlas-f%05d.png"),
      ]);
    }
  } else if (atlas) {
    await writeFile(join(framesDir, "atlas-f00000.png"), atlas.bytes);
  }

  const bits = f.superblock.quantBitsPos || 14;
  const invScale = 1 / ((1 << bits) - 1);
  let frameIdx = 0;

  for (const gop of f.gopIndex) {
    const chunk = Demuxer.chunkAt(f, gop);
    const aabb = chunk.aabb || f.superblock.aabb;
    const bmin = aabb.min;
    const sx = (aabb.max[0] - bmin[0]) * invScale;
    const sy = (aabb.max[1] - bmin[1]) * invScale;
    const sz = (aabb.max[2] - bmin[2]) * invScale;

    const gBlocks = Demuxer.geometryBlocks(f, chunk);
    let prevGeom = null;
    for (const blk of gBlocks) {
      const geom = blk.type === 0
        ? decodeGeometryBlock(blk.data)
        : decodePFrameBlock(blk.data, prevGeom);
      prevGeom = geom;

      const lines = [];
      for (let i = 0; i < geom.vertexCount; i++) {
        const x = (bmin[0] + geom.positionsQ[i * 4] * sx).toFixed(5);
        const y = (bmin[1] + geom.positionsQ[i * 4 + 1] * sy).toFixed(5);
        const z = (bmin[2] + geom.positionsQ[i * 4 + 2] * sz).toFixed(5);
        lines.push(`v ${x} ${y} ${z}`);
      }
      if (geom.uvsQ) {
        for (let i = 0; i < geom.vertexCount; i++) {
          const u = (geom.uvsQ[i * 2] / 65535).toFixed(5);
          const v = (1 - geom.uvsQ[i * 2 + 1] / 65535).toFixed(5);
          lines.push(`vt ${u} ${v}`);
        }
      }
      for (let t = 0; t < geom.indexCount; t += 3) {
        const a = geom.indices[t] + 1;
        const b = geom.indices[t + 1] + 1;
        const c = geom.indices[t + 2] + 1;
        if (geom.uvsQ) lines.push(`f ${a}/${a} ${b}/${b} ${c}/${c}`);
        else lines.push(`f ${a} ${b} ${c}`);
      }
      const pad = String(frameIdx).padStart(5, "0");
      await writeFile(join(framesDir, `mesh-f${pad}.obj`), lines.join("\n") + "\n", "utf8");
      if (!vid && atlas && frameIdx > 0) {
        await writeFile(join(framesDir, `atlas-f${pad}.png`), atlas.bytes);
      }
      frameIdx++;
    }
  }
  return { fps: Math.max(1, Math.round(f.header.fps || 15)), frameCount: frameIdx, hasVideo: !!vid };
}

async function runStudioJob(job) {
  const cliJs = join(ROOT, "packages", "encoder", "dist", "cli.js");
  const ff = findFfmpeg(ROOT);
  const ffExe = ff?.ffmpeg || "ffmpeg";
  const resultPath = join(job.dir, "result.ares");

  const setState = (stage, percent, message) => {
    job.stage = stage;
    job.percent = Math.max(0, Math.min(100, Math.round(percent)));
    job.message = message;
  };

  try {
    if (job.mode === "bake") {
      setState("demux", 15, "Extracting Quest .ares frames for studio edit bake…");
      const framesDir = join(job.dir, "frames");
      const info = await extractAresFramesToObjDir(job.inputPath, framesDir, ffExe);

      setState("bake", 55, `Baking ${info.frameCount} frame(s) with Quest 3D edits…`);
      const args = [cliJs, "encode", framesDir, "-o", resultPath, "--fps", String(info.fps), "--gop", "30", "--no-temporal"];
      if (info.hasVideo) args.push("--texture-codec", "vp9", "--tex-size", "1280", "--crf", "24");
      else args.push("--tex-size", "2048");
      if (job.editsPath) args.push("--edits", job.editsPath);
      await runChild(process.execPath, args, {
        cwd: ROOT,
        onLine: (line) => { job.lastLog = line; },
      });
    } else {
      // mode === "enhance" or "volumetric"
      setState("demux", 10, "Demuxing Quest HEVC video stream…");
      const ext = await extractAresVideo(job.inputPath, job.dir, ffExe);
      if (!ext.videoMp4) {
        throw new Error("Studio depth/volumetric upgrade requires a video .ares capture (use Bake mode for static TSDF objects)");
      }

      await ensureSamService((msg, pct) => setState("gpu-init", pct, msg));

      const cached = detectCachedModels();
      const depthModel = cached.vdaLarge ? "video-large" : "large";
      const wantVolumetric = job.mode === "volumetric";
      const subject = job.subject || (wantVolumetric ? "person" : "");

      // If Quest uploaded captured back-side reference frames (Scan Back), prepend them to the volumetric
      // input clip so SAM 3D Body + BodyColorAccumulator paint the person's REAL captured back onto the 360° mesh!
      let activeVideoMp4 = ext.videoMp4;
      if (wantVolumetric && job.backRefImages && job.backRefImages.length > 0) {
        setState("backrefs", 18, `Injecting ${job.backRefImages.length} captured 360° back-side reference view(s)…`);
        const refClips = [];
        for (let i = 0; i < job.backRefImages.length; i++) {
          const refMp4 = join(job.dir, `backref-${i}.mp4`);
          await runChild(ffExe, [
            "-y", "-hide_banner", "-loglevel", "error",
            "-loop", "1", "-t", String(2 / ext.fps), "-r", String(ext.fps),
            "-i", job.backRefImages[i],
            "-vf", `scale=${ext.width}:${ext.height}:force_original_aspect_ratio=decrease,pad=${ext.width}:${ext.height}:(ow-iw)/2:(oh-ih)/2`,
            "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
            refMp4,
          ]);
          refClips.push(refMp4);
        }
        refClips.push(ext.videoMp4);
        const concatList = join(job.dir, "concat-backrefs.txt");
        await writeFile(concatList, refClips.map((p) => `file '${p.replace(/\\/g, "/")}'`).join("\n") + "\n", "utf8");
        const combinedMp4 = join(job.dir, "source-with-backrefs.mp4");
        await runChild(ffExe, [
          "-y", "-hide_banner", "-loglevel", "error",
          "-f", "concat", "-safe", "0", "-i", concatList,
          "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
          combinedMp4,
        ]);
        activeVideoMp4 = combinedMp4;
      }

      const depthPayload = {
        video: activeVideoMp4,
        model: depthModel,
        fps: ext.fps,
        width: 518,
        ...(subject ? { subject } : {}),
        ...(wantVolumetric ? { volumetric: true } : {}),
      };

      setState("depth", 25, wantVolumetric
        ? `Running SAM 3 + MoGe-2 + SAM 3D Body (${depthModel})…`
        : `Running GPU Studio Depth (${depthModel}${subject ? ` + SAM 3 "${subject}"` : ""})…`);

      const started = await fetchJson(`${SAM_BASE}/depth/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(depthPayload),
      });

      const runDir = started.runDir || started.outDir;
      const depthJobId = started.jobId || started.id;
      let finalStatus = null;
      for (let poll = 0; poll < 900; poll++) {
        await new Promise((r) => setTimeout(r, 1000));
        const st = await fetchJson(`${SAM_BASE}/depth/status${depthJobId ? `?id=${encodeURIComponent(depthJobId)}` : ""}`);
        if (st.error) throw new Error("GPU depth service error: " + st.error);
        const frac = st.frames > 0 ? (st.doneFrames || st.completed || 0) / st.frames : 0;
        const phase = st.phase || st.stage || "depth";
        setState(phase, 25 + frac * 50, `PC GPU ${phase}: ${Math.round(frac * 100)}%`);
        if (st.done) {
          finalStatus = st;
          break;
        }
      }
      if (!finalStatus?.done) throw new Error("Timed out waiting for PC GPU depth service");

      const resolvedRunDir = finalStatus.runDir || finalStatus.outDir || runDir;
      if (!resolvedRunDir) throw new Error("Depth service did not return a runDir");

      setState("encode", 80, wantVolumetric
        ? "Assembling hybrid MoGe-2 + SAM 3D Body .ares…"
        : "Building high-res 2-layer LDI studio .ares…");

      const encArgs = [
        cliJs, "depth", activeVideoMp4,
        "--depth", resolvedRunDir,
        "-o", resultPath,
        "--grid", "224",
        "--sheets",
        "--tex-size", "1280",
        "--texture-codec", "vp9",
        "--crf", "24",
      ];
      if (wantVolumetric) encArgs.push("--volumetric");
      await runChild(process.execPath, encArgs, {
        cwd: ROOT,
        onLine: (line) => { job.lastLog = line; },
      });
    }

    const st = await stat(resultPath);
    job.resultPath = resultPath;
    job.resultBytes = st.size;
    job.done = true;
    setState("done", 100, `Studio upgrade ready (${(st.size / (1024 * 1024)).toFixed(1)} MB)`);
  } catch (err) {
    job.error = err?.message || String(err);
    job.done = true;
    setState("error", 100, "Failed: " + job.error);
    console.error(`[studio-upgrade] job ${job.id} failed:`, err);
  }
}

export function createStudioServer(opts = {}) {
  const outRoot = resolve(opts.outDir || join(ROOT, "captures", "studio-jobs"));

  const server = http.createServer(async (req, res) => {
    try {
      if (req.method === "OPTIONS") {
        res.writeHead(204, {
          "Access-Control-Allow-Origin": "*",
          "Access-Control-Allow-Methods": "GET, POST, HEAD, OPTIONS",
          "Access-Control-Allow-Headers": "Content-Type, X-Ares-Edits-Length, X-Ares-Poses-Length, X-Ares-BackRefs-Length, X-Ares-Mode, X-Ares-Subject",
        });
        res.end();
        return;
      }

      const url = new URL(req.url || "/", "http://localhost");
      const pathname = url.pathname;

      if (req.method === "GET" && pathname === "/studio/health") {
        let samOnline = false;
        try {
          const r = await fetch(`${SAM_BASE}/health`, { signal: AbortSignal.timeout(800) });
          samOnline = r.ok;
        } catch { /* offline until needed */ }
        sendJson(res, 200, {
          ok: true,
          service: "ares-studio-upgrade",
          port: opts.port || DEFAULT_PORT,
          ips: localLanIps(),
          ffmpeg: !!findFfmpeg(ROOT),
          samServiceOnline: samOnline,
          models: detectCachedModels(),
          activeJobs: Array.from(jobs.values()).filter((j) => !j.done).length,
        });
        return;
      }

      if (req.method === "POST" && pathname === "/studio/realtime-body") {
        const focal = Number(url.searchParams.get("focal") || 680);
        const jpgBuf = await readBody(req, 8 * 1024 * 1024);
        if (jpgBuf.length < 128) { sendJson(res, 400, { error: "empty image" }); return; }
        const result = await runInstantHmrFrame(jpgBuf, Number.isFinite(focal) && focal > 10 ? focal : 680);
        if (!result?.ok || !result.bin_b64) {
          sendJson(res, 500, { error: result?.error || "InstantHMR inference failed" });
          return;
        }
        const bin = Buffer.from(result.bin_b64, "base64");
        res.writeHead(200, {
          "Content-Type": "application/octet-stream",
          "Content-Length": bin.byteLength,
          "X-Ares-Body-Ms": String(result.ms || 0),
          "Access-Control-Allow-Origin": "*",
          "Cache-Control": "no-store",
        });
        res.end(bin);
        return;
      }

      if (req.method === "POST" && pathname === "/studio/upload") {
        const mode = (url.searchParams.get("mode") || req.headers["x-ares-mode"] || "enhance").toLowerCase();
        if (!["bake", "enhance", "volumetric"].includes(mode)) {
          sendJson(res, 400, { error: `unsupported mode: ${mode}` });
          return;
        }
        const rawName = url.searchParams.get("name") || "quest-capture.ares";
        const safeName = SAFE_NAME.test(rawName) ? rawName : "quest-capture.ares";
        const subject = (url.searchParams.get("subject") || req.headers["x-ares-subject"] || "").toString().trim();
        const editsLen = Math.max(0, Number(req.headers["x-ares-edits-length"] || 0) | 0);
        const posesLen = Math.max(0, Number(req.headers["x-ares-poses-length"] || 0) | 0);
        const backRefsLen = Math.max(0, Number(req.headers["x-ares-backrefs-length"] || 0) | 0);

        const body = await readBody(req, MAX_UPLOAD_BYTES);
        const sidecarTotal = editsLen + posesLen + backRefsLen;
        if (body.length < sidecarTotal + 64) {
          sendJson(res, 400, { error: "payload too small to contain valid .ares file" });
          return;
        }

        const id = `job-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
        const dir = join(outRoot, id);
        await mkdir(dir, { recursive: true });

        let off = 0;
        let editsPath = null;
        if (editsLen > 0) {
          editsPath = join(dir, "quest.edits.json");
          await writeFile(editsPath, body.subarray(off, off + editsLen));
          off += editsLen;
        }
        let posesPath = null;
        if (posesLen > 0) {
          posesPath = join(dir, "quest.poses.json");
          await writeFile(posesPath, body.subarray(off, off + posesLen));
          off += posesLen;
        }
        const backRefImages = [];
        if (backRefsLen > 0) {
          try {
            const parsed = JSON.parse(body.subarray(off, off + backRefsLen).toString("utf8"));
            if (Array.isArray(parsed?.images)) {
              for (let i = 0; i < parsed.images.length && i < 6; i++) {
                const imgPath = join(dir, `backref-${i}.jpg`);
                await writeFile(imgPath, Buffer.from(parsed.images[i], "base64"));
                backRefImages.push(imgPath);
              }
            }
          } catch { /* ignore malformed backrefs */ }
          off += backRefsLen;
        }
        const inputPath = join(dir, safeName.endsWith(".ares") ? safeName : `${safeName}.ares`);
        await writeFile(inputPath, body.subarray(off));

        const job = {
          id,
          name: safeName,
          mode,
          subject,
          dir,
          inputPath,
          editsPath,
          posesPath,
          backRefImages,
          stage: "queued",
          percent: 5,
          message: "Uploaded to PC Studio · starting…",
          done: false,
          error: null,
          resultPath: null,
          resultBytes: 0,
          createdAt: Date.now(),
        };
        jobs.set(id, job);
        void runStudioJob(job);

        sendJson(res, 202, {
          ok: true,
          id,
          mode,
          statusUrl: `/studio/jobs/${id}`,
          resultUrl: `/studio/jobs/${id}/result.ares`,
        });
        return;
      }

      const jobMatch = pathname.match(/^\/studio\/jobs\/([a-zA-Z0-9_-]+)(\/result\.ares)?$/);
      if (req.method === "GET" && jobMatch) {
        const job = jobs.get(jobMatch[1]);
        if (!job) { sendJson(res, 404, { error: "job not found" }); return; }
        if (!jobMatch[2]) {
          sendJson(res, 200, {
            id: job.id,
            mode: job.mode,
            stage: job.stage,
            percent: job.percent,
            message: job.message,
            done: job.done,
            error: job.error,
            resultBytes: job.resultBytes,
            resultUrl: job.resultPath ? `/studio/jobs/${job.id}/result.ares` : null,
          });
          return;
        }
        if (!job.done || !job.resultPath || !existsSync(job.resultPath)) {
          sendJson(res, 409, { error: job.error || "result not ready yet" });
          return;
        }
        const st = await stat(job.resultPath);
        res.writeHead(200, {
          "Content-Type": "application/octet-stream",
          "Content-Length": st.size,
          "Access-Control-Allow-Origin": "*",
          "Cache-Control": "no-store",
        });
        createReadStream(job.resultPath).pipe(res);
        return;
      }

      sendJson(res, 404, { error: "not found" });
    } catch (err) {
      sendJson(res, err?.status || 500, { error: err?.message || String(err) });
    }
  });

  return server;
}

if (resolve(process.argv[1] || "") === resolve(fileURLToPath(import.meta.url))) {
  const args = process.argv.slice(2);
  const getArg = (name, def) => {
    const i = args.indexOf(name);
    return i >= 0 && args[i + 1] ? args[i + 1] : def;
  };
  const port = Number(getArg("--port", DEFAULT_PORT));
  const host = getArg("--host", "0.0.0.0");
  const outDir = getArg("--out", join(ROOT, "captures", "studio-jobs"));
  const srv = createStudioServer({ port, outDir });
  srv.listen(port, host, () => {
    const models = detectCachedModels();
    console.log(`[ares-studio] Tier 2 Studio Upgrade server listening on http://${host}:${port}`);
    console.log(`[ares-studio] LAN IPs: ${localLanIps().join(", ") || "localhost"} · USB: adb reverse tcp:${port} tcp:${port}`);
    console.log(`[ares-studio] Cached GPU models: ${Object.entries(models).filter(([, v]) => v).map(([k]) => k).join(", ") || "none"}`);
  });
}
