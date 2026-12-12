#!/usr/bin/env node
/**
 * Live Direct-to-ARES Capture Bridge (Quest 3 + paired Galaxy S26 Ultra via nLode).
 *
 * Receives live calibrated RGB + metric/neural depth + mask frames over HTTP (USB `adb reverse`
 * or LAN/Tailscale), fuses multi-view metric geometry in real time, and writes a playable `.ares`
 * file (+ optional capture-assist sidecar bundle) via `LiveVolumetricEncoder`.
 *
 * Endpoints:
 *   GET  /live/status         Current session status, calibration, and clock sync offset
 *   POST /live/start          Begin a new live capture session
 *   POST /live/calibrate-tag  1-second screen-tag 6-DoF co-calibration for paired phone hero camera
 *   POST /live/clock-sample   Update NTP-style clock sync offset from nLode ping/pong timestamps
 *   POST /live/frame          Ingest one binary-envelope or JSON+base64 capture frame
 *   POST /live/finish         Flush final GOP, finalize `.ares`, and expose at /live/latest.ares
 *   POST /live/abort          Cancel an active capture and clean up scratch files
 *   GET  /live/latest.ares    Serve the latest finished `.ares` with HTTP 206 Range streaming
 *
 * Usage:
 *   npm run capture:bridge -- --port 8765 --out ./captures
 */
import http from "node:http";
import { createReadStream } from "node:fs";
import { mkdir, stat } from "node:fs/promises";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import {
  ClockSync,
  LiveVolumetricEncoder,
  questSensorIntrinsics,
  solvePhonePoseFromScreenTag,
  unityPoseToAresCamera,
} from "../packages/encoder/dist/index.js";

const DEFAULT_MAX_BODY_BYTES = 64 * 1024 * 1024;
const SAFE_NAME = /^[a-zA-Z0-9._-]+$/;

/**
 * Pack a binary `/live/frame` envelope:
 *   [u32 LE headerJsonByteLen][UTF-8 header JSON][concatenated binary buffers...]
 */
export function packLiveFrameEnvelope(header, buffers) {
  const hdrBytes = Buffer.from(JSON.stringify(header), "utf8");
  const totalPayload = buffers.reduce((s, b) => s + (b ? b.byteLength : 0), 0);
  const out = Buffer.allocUnsafe(4 + hdrBytes.byteLength + totalPayload);
  out.writeUInt32LE(hdrBytes.byteLength, 0);
  hdrBytes.copy(out, 4);
  let off = 4 + hdrBytes.byteLength;
  for (const b of buffers) {
    if (!b || !b.byteLength) continue;
    Buffer.from(b.buffer, b.byteOffset, b.byteLength).copy(out, off);
    off += b.byteLength;
  }
  return out;
}

function readBody(req, maxBytes) {
  return new Promise((resolveBody, rejectBody) => {
    const chunks = [];
    let total = 0;
    req.on("data", (chunk) => {
      total += chunk.length;
      if (total > maxBytes) {
        req.destroy();
        rejectBody(Object.assign(new Error(`request body exceeds limit (${maxBytes} bytes)`), { status: 413 }));
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => resolveBody(Buffer.concat(chunks, total)));
    req.on("error", rejectBody);
  });
}

function sliceAligned(buf, off, len) {
  if (!len) return null;
  if (off + len > buf.byteLength) throw Object.assign(new Error(`binary frame truncated at offset ${off} + ${len} > ${buf.byteLength}`), { status: 400 });
  // Copy into an aligned ArrayBuffer so Float32Array / Uint16Array views never fail byteOffset alignment.
  const copy = new Uint8Array(len);
  copy.set(buf.subarray(off, off + len));
  return copy;
}

function parseDepthSlice(bytes, fmt, label) {
  if (!bytes) return null;
  if (fmt === "u16mm") {
    if (bytes.byteLength % 2 !== 0) throw Object.assign(new Error(`${label}: u16mm byte length must be even`), { status: 400 });
    return new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
  }
  if (fmt === "f32m" || fmt === "f32") {
    if (bytes.byteLength % 4 !== 0) throw Object.assign(new Error(`${label}: f32 byte length must be divisible by 4`), { status: 400 });
    return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  }
  if (fmt === "u8") return bytes;
  throw Object.assign(new Error(`${label}: unsupported depth format ${JSON.stringify(fmt)}`), { status: 400 });
}

function resolvePose(viewDesc, fallbackPose, role) {
  if (viewDesc.pose && Array.isArray(viewDesc.pose.R_c2w) && Array.isArray(viewDesc.pose.position)) {
    return viewDesc.pose;
  }
  if (viewDesc.unityPose && Array.isArray(viewDesc.unityPose.position) && Array.isArray(viewDesc.unityPose.quatXYZW)) {
    return unityPoseToAresCamera(viewDesc.unityPose.position, viewDesc.unityPose.quatXYZW);
  }
  if (fallbackPose) return fallbackPose;
  // Default identity pose at origin looking down -Z (ARES convention).
  if (role === "primary") {
    return { R_c2w: [1, 0, 0, 0, -1, 0, 0, 0, -1], position: [0, 0, 0] };
  }
  throw Object.assign(new Error(`${role}: missing camera pose (provide pose, unityPose, or calibrate via /live/calibrate-tag)`), { status: 400 });
}

function decodeViewFromBinary(desc, buf, cursor, fallbackCalib, role) {
  if (!desc) return null;
  const rgbBytes = Number(desc.rgbBytes || 0);
  const metricBytes = Number(desc.metricDepthBytes || 0);
  const neuralBytes = Number(desc.neuralDepthBytes || 0);
  const maskBytes = Number(desc.maskBytes || 0);

  const rgb = sliceAligned(buf, cursor.off, rgbBytes); cursor.off += rgbBytes;
  const metricRaw = sliceAligned(buf, cursor.off, metricBytes); cursor.off += metricBytes;
  const neuralRaw = sliceAligned(buf, cursor.off, neuralBytes); cursor.off += neuralBytes;
  const mask = sliceAligned(buf, cursor.off, maskBytes); cursor.off += maskBytes;

  if (!rgb) throw Object.assign(new Error(`${role}: rgb payload is required`), { status: 400 });
  const rgbW = Number(desc.rgbWidth || desc.intrinsics?.width || fallbackCalib?.intrinsics?.width || 0);
  const rgbH = Number(desc.rgbHeight || desc.intrinsics?.height || fallbackCalib?.intrinsics?.height || 0);
  if (!(rgbW > 0 && rgbH > 0)) throw Object.assign(new Error(`${role}: rgbWidth and rgbHeight are required`), { status: 400 });

  const intrinsics = desc.intrinsics || fallbackCalib?.intrinsics || questSensorIntrinsics(rgbW, rgbH);
  const pose = resolvePose(desc, fallbackCalib?.pose, role);
  const metricDepth = parseDepthSlice(metricRaw, desc.metricDepthFormat || "u16mm", `${role}.metricDepth`);
  const neuralDepth = parseDepthSlice(neuralRaw, desc.neuralDepthFormat || "u8", `${role}.neuralDepth`);

  return {
    camera: { id: String(desc.id || role), intrinsics, pose },
    rgb,
    rgbWidth: rgbW,
    rgbHeight: rgbH,
    depthWidth: Number(desc.depthWidth || intrinsics.width),
    depthHeight: Number(desc.depthHeight || intrinsics.height),
    metricDepth,
    neuralDepth,
    mask,
    maskWidth: Number(desc.maskWidth || desc.depthWidth || intrinsics.width),
    maskHeight: Number(desc.maskHeight || desc.depthHeight || intrinsics.height),
  };
}

function decodeBase64Aligned(b64) {
  if (!b64) return null;
  const raw = Buffer.from(b64, "base64");
  const out = new Uint8Array(raw.byteLength);
  out.set(raw);
  return out;
}

function decodeViewFromJson(desc, fallbackCalib, role) {
  if (!desc) return null;
  const rgb = decodeBase64Aligned(desc.rgbBase64);
  if (!rgb) throw Object.assign(new Error(`${role}: rgbBase64 is required`), { status: 400 });
  const rgbW = Number(desc.rgbWidth || desc.intrinsics?.width || fallbackCalib?.intrinsics?.width || 0);
  const rgbH = Number(desc.rgbHeight || desc.intrinsics?.height || fallbackCalib?.intrinsics?.height || 0);
  if (!(rgbW > 0 && rgbH > 0)) throw Object.assign(new Error(`${role}: rgbWidth and rgbHeight are required`), { status: 400 });
  const intrinsics = desc.intrinsics || fallbackCalib?.intrinsics || questSensorIntrinsics(rgbW, rgbH);
  const pose = resolvePose(desc, fallbackCalib?.pose, role);
  const metricDepth = parseDepthSlice(decodeBase64Aligned(desc.metricDepthBase64), desc.metricDepthFormat || "u16mm", `${role}.metricDepth`);
  const neuralDepth = parseDepthSlice(decodeBase64Aligned(desc.neuralDepthBase64), desc.neuralDepthFormat || "u8", `${role}.neuralDepth`);
  const mask = decodeBase64Aligned(desc.maskBase64);
  return {
    camera: { id: String(desc.id || role), intrinsics, pose },
    rgb,
    rgbWidth: rgbW,
    rgbHeight: rgbH,
    depthWidth: Number(desc.depthWidth || intrinsics.width),
    depthHeight: Number(desc.depthHeight || intrinsics.height),
    metricDepth,
    neuralDepth,
    mask,
    maskWidth: Number(desc.maskWidth || desc.depthWidth || intrinsics.width),
    maskHeight: Number(desc.maskHeight || desc.depthHeight || intrinsics.height),
  };
}

function sendJson(res, status, obj) {
  const body = Buffer.from(JSON.stringify(obj), "utf8");
  res.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": body.byteLength,
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, HEAD, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Range",
    "Cache-Control": "no-store",
  });
  res.end(body);
}

/**
 * Create an HTTP live capture bridge server instance.
 * Call `await bridge.listen(port, host)` to bind; `await bridge.close()` to tear down cleanly.
 */
export function createCaptureBridge(opts = {}) {
  const outDir = resolve(opts.outDir || join(process.cwd(), "captures"));
  const maxBodyBytes = opts.maxBodyBytes || DEFAULT_MAX_BODY_BYTES;

  let encoder = null;
  let sessionName = null;
  let sessionOut = null;
  let sessionAssistDir = null;
  let latestAres = null;
  let latestResult = null;
  let latestMetrics = null;
  let heroCalib = null;
  let clockSync = new ClockSync(16);
  let queue = Promise.resolve();

  const enqueue = (fn) => {
    const next = queue.then(fn, fn);
    queue = next.catch(() => {});
    return next;
  };

  const handle = async (req, res) => {
    const method = req.method || "GET";
    const url = new URL(req.url || "/", "http://127.0.0.1");
    const path = url.pathname;

    if (method === "OPTIONS") {
      res.writeHead(204, {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, POST, HEAD, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type, Range",
      });
      res.end();
      return;
    }

    try {
      if (method === "GET" && path === "/live/status") {
        sendJson(res, 200, {
          ok: true,
          active: !!encoder,
          sessionName,
          sessionOut,
          frames: encoder ? encoder.pushedFrames : (latestResult?.frames ?? 0),
          latestAres,
          latestResult,
          latestMetrics,
          calibratedHero: heroCalib,
          clockSync: {
            offsetMs: clockSync.offsetMs,
            minRttMs: Number.isFinite(clockSync.minRttMs) ? clockSync.minRttMs : null,
          },
        });
        return;
      }

      if ((method === "GET" || method === "HEAD") && path === "/live/latest.ares") {
        if (!latestAres) { sendJson(res, 404, { ok: false, error: "no finished .ares capture yet" }); return; }
        const st = await stat(latestAres);
        const total = st.size;
        const rangeHdr = req.headers.range;
        const common = {
          "Content-Type": "application/octet-stream",
          "Accept-Ranges": "bytes",
          "Access-Control-Allow-Origin": "*",
          "Access-Control-Expose-Headers": "Content-Range, Accept-Ranges, Content-Length",
          "Cross-Origin-Resource-Policy": "cross-origin",
          "Cache-Control": "no-store",
        };
        if (rangeHdr) {
          const m = /^bytes=(\d*)-(\d*)$/.exec(rangeHdr.trim());
          if (!m) { res.writeHead(416, { "Content-Range": `bytes */${total}` }); res.end(); return; }
          let start = m[1] === "" ? Math.max(0, total - Number(m[2])) : Number(m[1]);
          let end = m[2] === "" ? total - 1 : Math.min(total - 1, Number(m[2]));
          if (!Number.isFinite(start) || !Number.isFinite(end) || start > end || start < 0 || start >= total) {
            res.writeHead(416, { "Content-Range": `bytes */${total}` });
            res.end();
            return;
          }
          res.writeHead(206, { ...common, "Content-Range": `bytes ${start}-${end}/${total}`, "Content-Length": end - start + 1 });
          if (method === "HEAD") { res.end(); return; }
          createReadStream(latestAres, { start, end }).pipe(res);
          return;
        }
        res.writeHead(200, { ...common, "Content-Length": total });
        if (method === "HEAD") { res.end(); return; }
        createReadStream(latestAres).pipe(res);
        return;
      }

      if (method === "POST" && path === "/live/calibrate-tag") {
        const body = JSON.parse((await readBody(req, maxBodyBytes)).toString("utf8"));
        if (body.unityPose) {
          const pose = unityPoseToAresCamera(body.unityPose.position, body.unityPose.quatXYZW);
          heroCalib = { pose, intrinsics: body.intrinsics || heroCalib?.intrinsics || null, observedSizeMeters: null, rmsErrorMeters: 0 };
        } else {
          const solved = solvePhonePoseFromScreenTag(body);
          heroCalib = {
            pose: solved.pose,
            intrinsics: body.intrinsics || heroCalib?.intrinsics || null,
            observedSizeMeters: solved.observedSizeMeters,
            rmsErrorMeters: solved.rmsErrorMeters,
          };
        }
        sendJson(res, 200, { ok: true, calibratedHero: heroCalib });
        return;
      }

      if (method === "POST" && path === "/live/clock-sample") {
        const body = JSON.parse((await readBody(req, maxBodyBytes)).toString("utf8"));
        clockSync.record(Number(body.tSendMs), Number(body.tPhoneMs), Number(body.tRecvMs));
        sendJson(res, 200, {
          ok: true,
          offsetMs: clockSync.offsetMs,
          minRttMs: Number.isFinite(clockSync.minRttMs) ? clockSync.minRttMs : null,
        });
        return;
      }

      if (method === "POST" && path === "/live/start") {
        const body = JSON.parse(((await readBody(req, maxBodyBytes)).toString("utf8")) || "{}");
        const result = await enqueue(async () => {
          if (encoder) {
            if (!body.replace) throw Object.assign(new Error("a live capture session is already active (finish, abort, or pass replace: true)"), { status: 409 });
            await encoder.abort();
            encoder = null;
          }
          await mkdir(outDir, { recursive: true });
          const rawName = String(body.name || `live-${Date.now()}`).replace(/\.ares$/i, "");
          if (!SAFE_NAME.test(rawName)) throw Object.assign(new Error(`invalid session name: ${JSON.stringify(rawName)}`), { status: 400 });
          sessionName = rawName;
          sessionOut = join(outDir, `${rawName}.ares`);
          sessionAssistDir = body.assist ? join(outDir, `${rawName}.assist`) : undefined;
          latestMetrics = null;
          encoder = await LiveVolumetricEncoder.open({
            out: sessionOut,
            fps: Number(body.fps || 30),
            gopLength: body.gopLength != null ? Number(body.gopLength) : 30,
            quantBitsPos: body.quantBitsPos != null ? Number(body.quantBitsPos) : 14,
            texSize: body.texSize != null ? Number(body.texSize) : 1024,
            texWidth: body.texWidth != null ? Number(body.texWidth) : undefined,
            texHeight: body.texHeight != null ? Number(body.texHeight) : undefined,
            codec: body.codec === "av1" ? "av1" : "vp9",
            crf: body.crf != null ? Number(body.crf) : 28,
            hwaccel: body.hwaccel || "auto",
            noTexture: !!body.noTexture,
            gridW: body.gridW != null ? Number(body.gridW) : 160,
            gridH: body.gridH != null ? Number(body.gridH) : 160,
            heroGridW: body.heroGridW != null ? Number(body.heroGridW) : undefined,
            heroGridH: body.heroGridH != null ? Number(body.heroGridH) : undefined,
            near: body.near != null ? Number(body.near) : 0.25,
            far: body.far != null ? Number(body.far) : 4.5,
            edge: body.edge != null ? Number(body.edge) : 0.08,
            sheets: !!body.sheets,
            heroPriority: body.heroPriority === "fill" ? "fill" : "best-angle",
            stabilizeAlpha: body.stabilizeAlpha != null ? Number(body.stabilizeAlpha) : 0.55,
            refineDepth: body.refineDepth !== false,
            straightLines: body.straightLines !== false,
            parallaxRefine: body.parallaxRefine !== false,
            autoMask: body.autoMask || "refine-only",
            center: body.center !== false,
            assistDir: sessionAssistDir,
            saveAssistRgb: !!body.saveAssistRgb,
            meta: body.meta && typeof body.meta === "object" ? body.meta : undefined,
          });
          return { ok: true, sessionName, out: sessionOut, assistDir: sessionAssistDir || null };
        });
        sendJson(res, 200, result);
        return;
      }

      if (method === "POST" && path === "/live/frame") {
        const raw = await readBody(req, maxBodyBytes);
        const ct = String(req.headers["content-type"] || "").toLowerCase();
        let frame;
        if (ct.includes("application/json")) {
          const body = JSON.parse(raw.toString("utf8"));
          frame = {
            timestampMs: body.timestampMs != null ? Number(body.timestampMs) : undefined,
            primary: decodeViewFromJson(body.primary, null, "primary"),
            hero: body.hero ? decodeViewFromJson(body.hero, heroCalib, "hero") : null,
          };
        } else {
          if (raw.byteLength < 4) throw Object.assign(new Error("binary frame too short"), { status: 400 });
          const hdrLen = raw.readUInt32LE(0);
          if (4 + hdrLen > raw.byteLength) throw Object.assign(new Error("binary frame headerLen exceeds payload"), { status: 400 });
          const header = JSON.parse(raw.subarray(4, 4 + hdrLen).toString("utf8"));
          const cursor = { off: 4 + hdrLen };
          frame = {
            timestampMs: header.timestampMs != null ? Number(header.timestampMs) : undefined,
            primary: decodeViewFromBinary(header.primary, raw, cursor, null, "primary"),
            hero: header.hero ? decodeViewFromBinary(header.hero, raw, cursor, heroCalib, "hero") : null,
          };
        }
        const metrics = await enqueue(async () => {
          if (!encoder) throw Object.assign(new Error("no active capture session — call POST /live/start first"), { status: 409 });
          const m = await encoder.pushFrame(frame);
          latestMetrics = m;
          return m;
        });
        sendJson(res, 200, { ok: true, ...metrics });
        return;
      }

      if (method === "POST" && path === "/live/finish") {
        const raw = await readBody(req, maxBodyBytes);
        const body = raw.byteLength ? JSON.parse(raw.toString("utf8")) : {};
        const done = await enqueue(async () => {
          if (!encoder) throw Object.assign(new Error("no active capture session"), { status: 409 });
          const enc = encoder;
          encoder = null;
          const resFinish = await enc.finish(body.meta && typeof body.meta === "object" ? body.meta : {});
          latestAres = resFinish.out;
          latestResult = resFinish;
          return resFinish;
        });
        sendJson(res, 200, { ok: true, ...done, latestUrl: "/live/latest.ares" });
        return;
      }

      if (method === "POST" && path === "/live/abort") {
        await enqueue(async () => {
          if (encoder) {
            await encoder.abort();
            encoder = null;
          }
        });
        sendJson(res, 200, { ok: true });
        return;
      }

      sendJson(res, 404, { ok: false, error: `unknown route ${method} ${path}` });
    } catch (err) {
      const status = typeof err?.status === "number" ? err.status : 500;
      sendJson(res, status, { ok: false, error: err instanceof Error ? err.message : String(err) });
    }
  };
  const server = http.createServer(handle);

  return {
    server,
    handle,
    listen(port = 8765, host = "127.0.0.1") {
      return new Promise((resolveListen, rejectListen) => {
        server.once("error", rejectListen);
        server.listen(port, host, () => {
          server.off("error", rejectListen);
          const addr = server.address();
          resolveListen(typeof addr === "object" && addr ? addr : { port, address: host });
        });
      });
    },
    async close() {
      await enqueue(async () => {
        if (encoder) {
          await encoder.abort();
          encoder = null;
        }
      });
      await new Promise((r) => server.close(() => r()));
    },
  };
}

// CLI entry point
const isDirect = process.argv[1] && resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url));
if (isDirect) {
  const args = process.argv.slice(2);
  const flag = (k, def) => {
    const i = args.indexOf(k);
    return i >= 0 && i + 1 < args.length ? args[i + 1] : def;
  };
  const port = Number(flag("--port", "8765"));
  const host = flag("--host", "0.0.0.0");
  const outDir = resolve(flag("--out", join(process.cwd(), "captures")));
  const bridge = createCaptureBridge({ outDir });
  bridge.listen(port, host).then((addr) => {
    console.log(`[ares-capture] listening on http://${addr.address}:${addr.port}`);
    console.log(`[ares-capture] output dir: ${outDir}`);
    console.log(`[ares-capture] tip: over USB run 'adb reverse tcp:${addr.port} tcp:${addr.port}' so Quest 3 posts to http://127.0.0.1:${addr.port}/live/*`);
  });
}
