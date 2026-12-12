#!/usr/bin/env python3
"""
Direct-to-ARES Live Capture Feeder via nLode (Galaxy S26 Ultra Hexagon NPU -> ARES capture-bridge).

Connects to a paired Snapdragon phone running nLode (e.g. Galaxy S26 Ultra over Tailscale or LAN),
runs live depth (ZipDepth compact 8-bit) and/or person segmentation (YOLO26n-seg) on the phone's
NPU, and streams binary envelopes straight into `tools/capture-bridge.mjs` to produce a playable
`.ares` volumetric video in real time.

Subcommands:
  python tools/nlode-live-capture.py pair  100.89.72.120 123456
  python tools/nlode-live-capture.py probe 100.89.72.120
  python tools/nlode-live-capture.py capture 100.89.72.120 --video clip.mp4 --name live-take1
  python tools/nlode-live-capture.py bench --frames 60 --mode dual --tex-size 512
"""
import argparse
import concurrent.futures
import glob
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request

# Locate sibling nLode repository for byte-exact protocol reuse.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NLODE_TOOLS = os.path.normpath(os.path.join(REPO_ROOT, "..", "nlode", "tools"))
if os.path.isdir(NLODE_TOOLS) and NLODE_TOOLS not in sys.path:
    sys.path.insert(0, NLODE_TOOLS)


def load_nlode():
    try:
        import offload_link  # type: ignore
        return offload_link
    except ImportError as exc:
        raise SystemExit(
            f"Could not import offload_link from {NLODE_TOOLS}: {exc}\n"
            "Ensure sibling repo '../nlode' exists."
        )


def ffmpeg_exe():
    for candidate in (
        os.environ.get("FFMPEG"),
        os.environ.get("FFMPEG_PATH"),
        r"C:\FFmpeg\bin\ffmpeg.exe",
        shutil.which("ffmpeg"),
    ):
        if candidate and os.path.exists(candidate):
            return candidate
    return "ffmpeg"


def http_json(base_url, path, payload=None, method=None, timeout=60):
    url = base_url.rstrip("/") + path
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method=method or ("POST" if payload is not None else "GET"),
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} on {path}: {body}") from exc


def http_binary(base_url, path, payload, timeout=60):
    url = base_url.rstrip("/") + path
    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={"Content-Type": "application/octet-stream"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} on {path}: {body}") from exc


def pack_envelope(header, buffers):
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    parts = [struct.pack("<I", len(hdr_bytes)), hdr_bytes]
    for buf in buffers:
        if buf:
            parts.append(buf)
    return b"".join(parts)


def rgb24_to_jpeg(rgb_bytes, width, height, quality=80, dst_size=None):
    """Encode RGB24 raw bytes to a baseline JPEG (optionally resized) for nLode picture jobs."""
    try:
        from PIL import Image
        img = Image.frombytes("RGB", (width, height), rgb_bytes)
        if dst_size and dst_size != (width, height):
            img = img.resize(dst_size, Image.Resampling.BILINEAR)
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=quality, subsampling=2, progressive=False)
        return out.getvalue(), img.width, img.height
    except ImportError:
        tw, th = dst_size if dst_size else (width, height)
        vf = ["-vf", f"scale={tw}:{th}:flags=bilinear"] if (tw, th) != (width, height) else []
        proc = subprocess.run(
            [
                ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-i", "-",
                *vf, "-frames:v", "1", "-q:v", str(max(2, min(31, int((100 - quality) / 3)))),
                "-f", "image2pipe", "-vcodec", "mjpeg", "-",
            ],
            input=rgb_bytes,
            capture_output=True,
            check=True,
        )
        return proc.stdout, tw, th


def compact_depth_to_u8(rec, ol):
    """Extract (depth_u8_bytes, dw, dh) from an nLode compact 8-bit or JPEG depth record."""
    dh, dw = spatial_dims_from_shape(rec["shape"])
    if "cells" in rec:
        return rec["cells"], dw, dh
    if "jpeg" in rec:
        from PIL import Image
        with Image.open(io.BytesIO(rec["jpeg"])) as im:
            gray = im.convert("L")
            if gray.size != (dw, dh):
                gray = gray.crop((0, 0, dw, dh))
            return gray.tobytes(), dw, dh
    raise RuntimeError(f"unsupported compact record format: {rec.get('format')}")


def read_video_rgb_frames(video_path, width, height, fps, max_frames, seek_sec=0.0):
    """Decode `max_frames` RGB24 frames from any video/image via ffmpeg pipe."""
    cmd = [
        ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
        *(["-ss", f"{seek_sec:.3f}"] if seek_sec > 0 else []),
        "-i", video_path,
        "-vf", f"fps={fps},scale={width}:{height}:flags=bilinear",
        "-frames:v", str(max_frames),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frame_bytes = width * height * 3
    frames = []
    try:
        while len(frames) < max_frames:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            frames.append(buf)
    finally:
        proc.stdout.close()
        err = proc.stderr.read().decode("utf-8", errors="replace")
        proc.stderr.close()
        rc = proc.wait()
        if rc != 0 and not frames:
            raise RuntimeError(f"ffmpeg decode failed ({rc}): {err.strip()}")
    return frames


def read_dir_rgb_frames(frames_dir, width, height, max_frames):
    """Read image files from a directory and resize to RGB24 via Pillow or ffmpeg."""
    paths = sorted(
        p for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp")
        for p in glob.glob(os.path.join(frames_dir, ext))
    )[:max_frames]
    if not paths:
        raise RuntimeError(f"No image files found in {frames_dir}")
    out = []
    try:
        from PIL import Image
        for p in paths:
            with Image.open(p) as im:
                out.append(im.convert("RGB").resize((width, height), Image.Resampling.BILINEAR).tobytes())
        return out
    except ImportError:
        for p in paths:
            out.extend(read_video_rgb_frames(p, width, height, 1, 1))
        return out


def spatial_dims_from_shape(shape):
    """Extract (H, W) from common depth tensor shapes like [1, H, W, 1], [1, 1, H, W], [1, H, W], [H, W]."""
    non_one = [d for d in shape if d > 1]
    if len(non_one) >= 2:
        return non_one[0], non_one[1]
    if len(shape) >= 2:
        return shape[-2], shape[-1]
    raise ValueError(f"cannot infer 2D size from shape {shape}")


def find_picture_port(model_entry, ol):
    for idx, inp in enumerate(model_entry.get("inputs", [])):
        if ol.picture_layout(inp["shape"]) is not None and inp["dtype"] in ("uint8", "float32"):
            return idx
    return None


def pick_model(models, requested, keywords):
    if requested and requested != "auto":
        if requested.lower() == "none":
            return None
        for m in models:
            if m["id"] == requested:
                return m
        raise SystemExit(f"Model {requested!r} not found on phone. Available: {[m['id'] for m in models]}")
    for kw in keywords:
        for m in models:
            if kw in m["id"].lower():
                return m
    return None


def render_yolo_foreground_mask(yolo_result, mode="auto"):
    """
    Rasterize YOLO26n-seg instances into a uint8 foreground mask (0 or 255).
    Modes:
      - "person": person instances only (COCO cls 0)
      - "object": non-person foreground objects (COCO cls != 0, area <= 75% frame)
      - "person+object" / "auto": people AND salient foreground objects (filtering full-frame bg boxes)
      - "all": every detected instance
    """
    gw, gh = yolo_result["grid"]
    mask = bytearray(gw * gh)
    any_hit = False
    persons = 0
    objects = 0
    for inst in yolo_result["instances"]:
        cls = inst["cls"]
        if mode == "person" and cls != 0:
            continue
        if mode == "object" and cls == 0:
            continue
        box = inst.get("box", [0, 0, 1, 1])
        area = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
        # Ignore giant > 85% non-person background boxes (e.g. entire wall/room tagged as bed/dining table)
        if mode in ("auto", "person+object", "object") and cls != 0 and area > 0.85:
            continue
        if "rect" not in inst or "cells" not in inst:
            continue
        rx, ry, rw, rh = inst["rect"]
        cells = inst["cells"]
        wrote = False
        for dy in range(rh):
            row = (ry + dy) * gw + rx
            src = dy * rw
            for dx in range(rw):
                if cells[src + dx]:
                    mask[row + dx] = 255
                    wrote = True
        if wrote:
            any_hit = True
            if cls == 0:
                persons += 1
            else:
                objects += 1
    return bytes(mask), gw, gh, any_hit, persons, objects


def wait_for_job(headset, job_id, timeout_s=2.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and headset.error is None:
        for idx in range(len(headset.results) - 1, -1, -1):
            r = headset.results[idx]
            if r.get("job_id") == job_id:
                headset.results.pop(idx)
                return r
        time.sleep(0.002)
    return None


def run_job_with_retry(headset, next_id_fn, make_msg_fn, timeout_s=2.0, retries=3):
    """Send an nLode UDP job and retry cleanly if any UDP datagram drops in transit."""
    last = None
    for attempt in range(retries):
        jid = next_id_fn()
        headset.send_now(jid, make_msg_fn())
        res = wait_for_job(headset, jid, timeout_s=timeout_s)
        if res is not None:
            return res
        last = res
        if headset.error:
            raise RuntimeError(f"nLode link error: {headset.error}")
        time.sleep(0.03 * (attempt + 1))
    return last


def cmd_pair(args):
    ol = load_nlode()
    return ol.run_pair(argparse.Namespace(host=args.host, code=args.code))


def cmd_probe(args):
    ol = load_nlode()
    headset = ol.connected(args.host)
    try:
        info = headset.request("probe", seconds=30, load=bool(args.load))
        print(json.dumps(info, indent=2))
    finally:
        if seg_headset is not None:
            seg_headset.close()
        headset.close()
    return 0


def cmd_capture(args):
    ol = load_nlode()
    headset = ol.connected(args.host)
    seg_headset = None
    try:
        listing = headset.request("models", seconds=30)
        models = listing.get("models", [])
        depth_m = pick_model(models, args.depth_model, ("zipdepth", "depth"))
        seg_m = pick_model(models, args.seg_model, ("yolo26n-seg", "yolo", "seg"))
        if not depth_m:
            raise SystemExit(f"No depth model found on phone. Installed: {[m['id'] for m in models]}")

        for m in (depth_m, seg_m):
            if m and not m.get("inputs"):
                loaded = headset.request("load", seconds=60, id=m["id"])
                if not loaded or not loaded.get("ok"):
                    raise SystemExit(f"Failed to load {m['id']}: {loaded}")
                m.update(loaded["model"])

        depth_port = find_picture_port(depth_m, ol)
        seg_port = find_picture_port(seg_m, ol) if seg_m else None
        if depth_port is None:
            raise SystemExit(f"Depth model {depth_m['id']} has no picture-compatible input port")
        if seg_m and seg_port is None:
            print(f"[warn] Seg model {seg_m['id']} has no picture input port; continuing without live mask")
            seg_m = None

        use_seg = seg_m is not None and args.mask_mode != "off"
        if use_seg:
            # Per nLode spec: give each concurrent model stream its own session so UDP reassembly never contends!
            seg_headset = ol.connected(args.host)

        print(
            f"[nlode] connected to {args.host} ({headset.caps.get('soc', '?')}, accels={headset.caps.get('accels', '?')}) "
            f"| depth={depth_m['id']} | seg={seg_m['id'] if seg_m else 'none'}"
        )

        # Load RGB frames from video or image folder
        if args.video:
            frames = read_video_rgb_frames(args.video, args.width, args.height, args.fps, args.frames, seek_sec=args.seek)
        elif args.frames_dir:
            frames = read_dir_rgb_frames(args.frames_dir, args.width, args.height, args.frames)
        else:
            raise SystemExit("Provide either --video <file> or --frames-dir <dir>")
        if not frames:
            raise SystemExit("Zero frames decoded from input source")

        # Start bridge capture session (use native camera texWidth x texHeight by default for zero-copy!)
        tex_w = args.tex_size if args.tex_size > 0 else (args.width & ~1)
        tex_h = args.tex_size if args.tex_size > 0 else (args.height & ~1)
        start = http_json(args.bridge, "/live/start", {
            "name": args.name,
            "fps": args.fps,
            "gopLength": args.gop,
            "texWidth": tex_w,
            "texHeight": tex_h,
            "codec": args.codec,
            "crf": args.crf,
            "hwaccel": args.hwaccel,
            "gridW": args.grid,
            "gridH": max(16, round(args.grid * args.height / args.width)),
            "near": args.near,
            "far": args.far,
            "sheets": args.sheets,
            "assist": args.assist,
            "refineDepth": not args.no_refine_depth,
            "straightLines": not args.no_straight_lines,
            "autoMask": "off" if args.mask_mode == "off" else ("auto" if args.mask_mode in ("auto", "object") else "refine-only"),
            "replace": True,
        })
        print(f"[bridge] started session {start['sessionName']} ({tex_w}x{tex_h} {args.codec}) -> {start['out']}")

        fx = args.width / (2.0 * math.tan(math.radians(args.fov_x * 0.5)))
        intrinsics = {
            "width": args.width, "height": args.height,
            "fx": fx, "fy": fx,
            "cx": args.width * 0.5, "cy": args.height * 0.5,
        }
        job_id = [100]
        def next_jid():
            j = job_id[0]
            job_id[0] += 1
            return j

        compact_spec = ol.parse_formats(args.depth_format)
        depth_ms_list, seg_ms_list, bridge_ms_list = [], [], []
        seg_hits = 0
        last_mask = None  # (bytes, mw, mh, hold_left)
        t_all = time.perf_counter()

        # Overlap PC bridge HTTP POST with phone Hexagon NPU + Adreno GPU inference!
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as upload_pool:
            in_flight_upload = None

            def upload_one(envelope, fi_idx, d_rtt, d_model_ms):
                tb0 = time.perf_counter()
                ack = http_binary(args.bridge, "/live/frame", envelope)
                b_ms = (time.perf_counter() - tb0) * 1000.0
                bridge_ms_list.append(b_ms)
                if (fi_idx + 1) % 10 == 0 or fi_idx + 1 == len(frames):
                    sl_n = ack.get("straightLinesEnforced", 0)
                    sl_m = ack.get("straightLineMode", "off")
                    print(
                        f"  frame {fi_idx + 1}/{len(frames)} | depth_rtt={d_rtt:.1f}ms "
                        f"(npu {d_model_ms:.1f}ms) | tris={ack['primaryTriangles']} | lines={sl_n}({sl_m}) | bridge={b_ms:.1f}ms"
                    )
                return ack

            for fi, rgb in enumerate(frames):
                t0 = time.perf_counter()
                jpeg_d, jw, jh = rgb24_to_jpeg(rgb, args.width, args.height, quality=80)
                capture_us = int(t0 * 1e6)

                d_msg = ol.encode_picture_job(
                    capture_us, depth_m["id"], depth_port, jw, jh, jpeg_d,
                    compact=compact_spec,
                )
                # Fire BOTH zipdepth (Hexagon NPU session) and yolo26n-seg (Adreno GPU session) concurrently!
                d_jid = next_jid()
                headset.send_now(d_jid, d_msg)

                s_jid = None
                if seg_headset is not None:
                    jpeg_s, sw, sh = rgb24_to_jpeg(rgb, args.width, args.height, quality=76, dst_size=(320, 320))
                    gw = min(320, args.width)
                    gh = min(320, args.height)
                    s_msg = ol.encode_picture_job(
                        capture_us, seg_m["id"], seg_port, sw, sh, jpeg_s,
                        yolo=(gw, gh, int(0.35 * 65535), 8),
                    )
                    s_jid = next_jid()
                    seg_headset.send_now(s_jid, s_msg)

                d_res = wait_for_job(headset, d_jid, timeout_s=1.2)
                if d_res is None:
                    d_res = run_job_with_retry(headset, next_jid, lambda: d_msg, timeout_s=1.5, retries=3)
                if not d_res or d_res["status"] != ol.STATUS_OK:
                    raise RuntimeError(f"frame {fi}: depth job failed (res={d_res}, link_err={headset.error})")
                depth_ms_list.append(d_res["round_trip_ms"])

                rec = d_res["compact"][0] if d_res.get("compact") else None
                if not rec:
                    raise RuntimeError(f"frame {fi}: expected compact depth output, got {d_res}")
                depth_u8, dw, dh = compact_depth_to_u8(rec, ol)
                if args.invert_depth:
                    depth_u8 = bytes(255 - b for b in depth_u8)

                mask_u8 = None
                mw, mh = 0, 0
                if s_jid is not None and seg_headset is not None:
                    s_res = wait_for_job(seg_headset, s_jid, timeout_s=0.35)
                    if s_res and s_res["status"] == ol.STATUS_OK and s_res.get("yolo"):
                        seg_ms_list.append(s_res["round_trip_ms"])
                        m_bytes, mw, mh, hit, _np, _no = render_yolo_foreground_mask(s_res["yolo"], mode=args.mask_mode)
                        if hit:
                            mask_u8 = m_bytes
                            last_mask = (m_bytes, mw, mh, 3)
                            seg_hits += 1
                        elif last_mask and last_mask[3] > 0:
                            mask_u8, mw, mh, left = last_mask
                            last_mask = (mask_u8, mw, mh, left - 1)

                primary_desc = {
                    "id": "nlode-live",
                    "intrinsics": intrinsics,
                    "unityPose": {"position": [0, 1.2, 0], "quatXYZW": [0, 0, 0, 1]},
                    "rgbWidth": args.width, "rgbHeight": args.height, "rgbBytes": len(rgb),
                    "depthWidth": dw, "depthHeight": dh,
                    "neuralDepthFormat": "u8", "neuralDepthBytes": len(depth_u8),
                }
                payloads = [rgb, depth_u8]
                if mask_u8 is not None:
                    primary_desc.update({"maskWidth": mw, "maskHeight": mh, "maskBytes": len(mask_u8)})
                    payloads.append(mask_u8)

                env = pack_envelope(
                    {"timestampMs": fi * (1000.0 / args.fps), "primary": primary_desc},
                    payloads,
                )
                if in_flight_upload is not None:
                    in_flight_upload.result()
                in_flight_upload = upload_pool.submit(
                    upload_one, env, fi, d_res["round_trip_ms"], d_res["model_ms"]
                )

            if in_flight_upload is not None:
                in_flight_upload.result()

        fin = http_json(args.bridge, "/live/finish", {
            "meta": {
                "nlode.soc": str(headset.caps.get("soc", "unknown")),
                "nlode.depthModel": depth_m["id"],
                "nlode.segModel": seg_m["id"] if seg_m else "none",
            }
        })
        elapsed = time.perf_counter() - t_all
        seg_med = sorted(seg_ms_list)[len(seg_ms_list) // 2] if seg_ms_list else 0.0
        print(
            f"[done] {fin['frames']} frames -> {fin['out']} "
            f"({fin['sizeBytes'] / 1024:.1f} KB, {fin['sizeBytes'] / max(1, fin['frames']) / 1024:.2f} KB/frame) "
            f"| temporal={fin['temporalFrames']} intra={fin['intraFrames']} "
            f"| depth_rtt_med={sorted(depth_ms_list)[len(depth_ms_list)//2]:.1f}ms "
            f"| seg_rtt_med={seg_med:.1f}ms (masked {seg_hits}/{len(frames)}) "
            f"| total={elapsed:.2f}s ({fin['frames']/elapsed:.1f} fps)"
        )
        return 0
    finally:
        if seg_headset is not None:
            seg_headset.close()
        headset.close()


def render_textured_performer(width, height, fx, fy, eye, target, t_sec, real_tex=None):
    """Synthesize a moving 3D articulated torso+head+arms performer seen from any camera pose."""
    # Orthonormal OpenCV camera basis looking from eye -> target
    fz = [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]
    fl = math.hypot(*fz)
    z_ax = [v / fl for v in fz]
    up = [0.0, 1.0, 0.0]
    rx = [z_ax[1] * up[2] - z_ax[2] * up[1], z_ax[2] * up[0] - z_ax[0] * up[2], z_ax[0] * up[1] - z_ax[1] * up[0]]
    rl = math.hypot(*rx)
    x_ax = [v / rl for v in rx]
    y_ax = [z_ax[1] * x_ax[2] - z_ax[2] * x_ax[1], z_ax[2] * x_ax[0] - z_ax[0] * x_ax[2], z_ax[0] * x_ax[1] - z_ax[1] * x_ax[0]]
    R = [x_ax[0], y_ax[0], z_ax[0], x_ax[1], y_ax[1], z_ax[1], x_ax[2], y_ax[2], z_ax[2]]

    # 4-sphere articulated performer (torso + head + waving left/right hands)
    sway = math.sin(t_sec * 2.2) * 0.14
    wave = math.sin(t_sec * 4.0) * 0.18
    spheres = [
        ([sway, 1.00, -1.80], 0.28, (220, 120, 80)),                     # torso
        ([sway * 1.1, 1.40, -1.78], 0.15, (235, 195, 165)),              # head
        ([sway - 0.34, 1.08 + wave, -1.70], 0.11, (75, 175, 240)),       # left arm/hand
        ([sway + 0.34, 1.08 - wave, -1.70], 0.11, (90, 220, 145)),       # right arm/hand
    ]

    rgb = bytearray(width * height * 3)
    depth_mm = bytearray(width * height * 2)
    neural_u8 = bytearray(width * height)
    mask = bytearray(width * height)
    cx, cy = width * 0.5, height * 0.5
    inv_near, inv_far = 1.0 / 0.5, 1.0 / 3.8

    for py in range(height):
        ry = (py + 0.5 - cy) / fy
        for px in range(width):
            rx_c = (px + 0.5 - cx) / fx
            dx = R[0] * rx_c + R[1] * ry + R[2]
            dy = R[3] * rx_c + R[4] * ry + R[5]
            dz = R[6] * rx_c + R[7] * ry + R[8]
            dl = math.hypot(dx, dy, dz)
            ux, uy, uz = dx / dl, dy / dl, dz / dl

            best_t = 1e9
            best_hit = None
            best_col = None
            best_n = None
            for sc, rad, col in spheres:
                ocx, ocy, ocz = eye[0] - sc[0], eye[1] - sc[1], eye[2] - sc[2]
                b = ocx * ux + ocy * uy + ocz * uz
                c = ocx * ocx + ocy * ocy + ocz * ocz - rad * rad
                disc = b * b - c
                if disc > 0.0:
                    t = -b - math.sqrt(disc)
                    if 0.2 < t < best_t:
                        best_t = t
                        hx, hy, hz = eye[0] + ux * t, eye[1] + uy * t, eye[2] + uz * t
                        best_hit = (hx, hy, hz)
                        best_col = col
                        best_n = ((hx - sc[0]) / rad, (hy - sc[1]) / rad, (hz - sc[2]) / rad)

            idx = py * width + px
            if best_hit is not None:
                # Camera optical-axis depth
                vx, vy, vz = best_hit[0] - eye[0], best_hit[1] - eye[1], best_hit[2] - eye[2]
                z = R[2] * vx + R[5] * vy + R[8] * vz
                if z > 0.2:
                    mask[idx] = 255
                    struct.pack_into("<H", depth_mm, idx * 2, max(1, min(65535, int(round(z * 1000.0)))))
                    disp = max(0.0, min(1.0, (1.0 / z - inv_far) / (inv_near - inv_far)))
                    neural_u8[idx] = int(round(disp * 255.0))
                    # Checker + Lambert shading so visual inspection in WebGPU shows crisp 3D geometry
                    light = max(0.25, 0.35 * best_n[0] + 0.75 * best_n[1] + 0.55 * best_n[2])
                    pat = 1.0 if ((int((best_hit[0] + 5) * 16) + int((best_hit[1] + 5) * 16)) & 1) == 0 else 0.78
                    if real_tex is not None:
                        ti = ((py % real_tex[1]) * real_tex[0] + (px % real_tex[0])) * 3
                        r0, g0, b0 = real_tex[2][ti], real_tex[2][ti + 1], real_tex[2][ti + 2]
                        r = int(min(255, (0.55 * r0 + 0.45 * best_col[0]) * light))
                        g = int(min(255, (0.55 * g0 + 0.45 * best_col[1]) * light))
                        b = int(min(255, (0.55 * b0 + 0.45 * best_col[2]) * light))
                    else:
                        r = int(min(255, best_col[0] * light * pat))
                        g = int(min(255, best_col[1] * light * pat))
                        b = int(min(255, best_col[2] * light * pat))
                    o = idx * 3
                    rgb[o], rgb[o + 1], rgb[o + 2] = r, g, b
                    continue
            o = idx * 3
            rgb[o], rgb[o + 1], rgb[o + 2] = 18, 22, 28

    return {"R_c2w": R, "position": list(eye)}, bytes(rgb), bytes(depth_mm), bytes(neural_u8), bytes(mask)


def cmd_bench(args):
    """Run an end-to-end live capture throughput benchmark over HTTP against capture-bridge."""
    W, H = args.width, args.height
    fx = W * 0.95
    target = [0.0, 1.05, -1.80]
    quest_eye = [0.0, 1.15, 0.0]
    s26_eye = [1.45, 1.10, -1.10]  # ~65 deg secondary hero camera

    # Calibrate S26 hero pose via /live/calibrate-tag when in dual mode
    dual = args.mode == "dual"
    if dual:
        s26_pose, _, _, _, _ = render_textured_performer(8, 8, 8.0, 8.0, s26_eye, target, 0.0)
        R = s26_pose["R_c2w"]
        sx, sy = (R[0], R[3], R[6]), (R[1], R[4], R[7])
        hw, hh = 0.035, 0.072
        corner = lambda u, v: [s26_eye[k] + sx[k] * u + sy[k] * v for k in range(3)]
        cal = http_json(args.bridge, "/live/calibrate-tag", {
            "topLeft": corner(-hw, -hh), "topRight": corner(hw, -hh),
            "bottomRight": corner(hw, hh), "bottomLeft": corner(-hw, hh),
            "intrinsics": {"width": W, "height": H, "fx": fx * 1.1, "fy": fx * 1.1, "cx": W * 0.5, "cy": H * 0.5},
        })
        print(f"[bench] calibrated S26 Ultra hero via screen tag: rms={cal['calibratedHero']['rmsErrorMeters']:.2e} m")

    start = http_json(args.bridge, "/live/start", {
        "name": args.name,
        "fps": args.fps,
        "gopLength": args.gop,
        "texSize": args.tex_size,
        "codec": args.codec,
        "crf": args.crf,
        "hwaccel": args.hwaccel,
        "gridW": args.grid,
        "gridH": args.grid,
        "near": 0.3,
        "far": 4.2,
        "sheets": not dual,
        "assist": args.assist,
        "replace": True,
    })
    print(f"[bench] session {start['sessionName']} ({args.mode}, {args.frames}f, grid {args.grid}x{args.grid}, {args.codec} {args.tex_size}^2)")

    # Pre-render frames so HTTP + encoder timings measure the live pipeline cleanly.
    prepared = []
    for f in range(args.frames):
        t_sec = f / float(args.fps)
        qp, qrgb, qmm, qn8, qm = render_textured_performer(W, H, fx, fx, quest_eye, target, t_sec)
        header = {
            "timestampMs": t_sec * 1000.0,
            "primary": {
                "id": "quest3-left",
                "intrinsics": {"width": W, "height": H, "fx": fx, "fy": fx, "cx": W * 0.5, "cy": H * 0.5},
                "pose": qp,
                "rgbWidth": W, "rgbHeight": H, "rgbBytes": len(qrgb),
                "depthWidth": W, "depthHeight": H,
                "metricDepthFormat": "u16mm", "metricDepthBytes": len(qmm),
                "neuralDepthFormat": "u8", "neuralDepthBytes": len(qn8),
                "maskWidth": W, "maskHeight": H, "maskBytes": len(qm),
            },
        }
        bufs = [qrgb, qmm, qn8, qm]
        if dual:
            # S26 Ultra hero sends ONLY RGB + neural ZipDepth u8 + YOLO mask (cross-view metric anchored!)
            _, hrgb, _, hn8, hm = render_textured_performer(W, H, fx * 1.1, fx * 1.1, s26_eye, target, t_sec)
            header["hero"] = {
                "id": "s26-ultra-hero",
                "rgbWidth": W, "rgbHeight": H, "rgbBytes": len(hrgb),
                "depthWidth": W, "depthHeight": H,
                "neuralDepthFormat": "u8", "neuralDepthBytes": len(hn8),
                "maskWidth": W, "maskHeight": H, "maskBytes": len(hm),
            }
            bufs.extend([hrgb, hn8, hm])
        prepared.append(pack_envelope(header, bufs))

    t0 = time.perf_counter()
    frame_ms = []
    p_tris, h_tris = [], []
    for f, env in enumerate(prepared):
        tf = time.perf_counter()
        ack = http_binary(args.bridge, "/live/frame", env)
        frame_ms.append((time.perf_counter() - tf) * 1000.0)
        p_tris.append(ack["primaryTriangles"])
        h_tris.append(ack["heroTriangles"])
    fin = http_json(args.bridge, "/live/finish", {})
    total_s = time.perf_counter() - t0
    frame_ms_sorted = sorted(frame_ms)
    p50 = frame_ms_sorted[len(frame_ms_sorted) // 2]
    p95 = frame_ms_sorted[min(len(frame_ms_sorted) - 1, int(len(frame_ms_sorted) * 0.95))]
    print(
        f"[bench] DONE: {fin['frames']} frames in {total_s:.2f}s ({fin['frames'] / total_s:.1f} fps wall) "
        f"| per-frame p50={p50:.1f}ms p95={p95:.1f}ms\n"
        f"        output: {fin['out']} ({fin['sizeBytes'] / 1024:.1f} KB, {fin['sizeBytes'] / fin['frames'] / 1024:.2f} KB/frame)\n"
        f"        geom: temporal={fin['temporalFrames']} intra={fin['intraFrames']} "
        f"| avg tris primary={sum(p_tris)//len(p_tris)} hero={sum(h_tris)//len(h_tris)} "
        f"| fused primary={fin['fusedPrimaryFrames']}/{fin['frames']} hero={fin['fusedHeroFrames']}/{fin['frames']}"
    )
    return 0


def main():
    p = argparse.ArgumentParser(description="Direct-to-ARES nLode live capture feeder & benchmark")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("pair", help="Pair this PC with the phone's nLode service")
    sp.add_argument("host", help="Phone IP or Tailscale name (e.g. 100.89.72.120)")
    sp.add_argument("code", help="6-digit pairing code shown on the phone")
    sp.set_defaults(fn=cmd_pair)

    spr = sub.add_parser("probe", help="Inspect paired phone NPU models & capabilities")
    spr.add_argument("host")
    spr.add_argument("--load", action="store_true")
    spr.set_defaults(fn=cmd_probe)

    sc = sub.add_parser("capture", help="Stream video/images through S26 Ultra nLode NPU into ARES bridge")
    sc.add_argument("host", help="Phone IP or Tailscale name (e.g. 100.89.72.120)")
    sc.add_argument("--video", help="Input video file (mp4/mov/webm)")
    sc.add_argument("--frames-dir", help="Input directory of images")
    sc.add_argument("--bridge", default="http://127.0.0.1:8765")
    sc.add_argument("--name", default="nlode-live-take")
    sc.add_argument("--frames", type=int, default=60)
    sc.add_argument("--seek", type=float, default=0.0, help="Start offset in seconds for --video")
    sc.add_argument("--fps", type=int, default=30)
    sc.add_argument("--gop", type=int, default=30)
    sc.add_argument("--width", type=int, default=384)
    sc.add_argument("--height", type=int, default=384)
    sc.add_argument("--fov-x", type=float, default=73.0)
    sc.add_argument("--grid", type=int, default=128)
    sc.add_argument("--tex-size", type=int, default=0, help="Square atlas size (0 = native zero-copy width x height)")
    sc.add_argument("--codec", choices=("vp9", "av1"), default="vp9")
    sc.add_argument("--crf", type=int, default=28)
    sc.add_argument("--hwaccel", default="auto")
    sc.add_argument("--near", type=float, default=0.4)
    sc.add_argument("--far", type=float, default=3.8)
    sc.add_argument("--depth-model", default="auto")
    sc.add_argument("--depth-format", default="jpeg:92", help="nLode compact output format: jpeg:92 (fast, ~15KB) or 8-bit")
    sc.add_argument("--seg-model", default="auto")
    sc.add_argument("--invert-depth", action="store_true")
    sc.add_argument("--mask-mode", choices=("auto", "person", "object", "person+object", "all", "off"), default="auto",
                    help="Auto-masking mode: auto (YOLO people+objects + depth-salience fallback), person, object, person+object, all, or off")
    sc.add_argument("--no-refine-depth", action="store_true", help="Disable RGB-guided inverse-depth edge refinement")
    sc.add_argument("--no-straight-lines", action="store_true", help="Disable 3D straight-line collinearity regularization")
    sc.add_argument("--sheets", action="store_true", default=True)
    sc.add_argument("--no-sheets", dest="sheets", action="store_false")
    sc.add_argument("--assist", action="store_true")
    sc.set_defaults(fn=cmd_capture)

    sb = sub.add_parser("bench", help="Benchmark end-to-end live bridge + encoder throughput")
    sb.add_argument("--bridge", default="http://127.0.0.1:8765")
    sb.add_argument("--name", default="live-bench")
    sb.add_argument("--mode", choices=("dual", "sheets"), default="dual")
    sb.add_argument("--frames", type=int, default=60)
    sb.add_argument("--fps", type=int, default=30)
    sb.add_argument("--gop", type=int, default=30)
    sb.add_argument("--width", type=int, default=128)
    sb.add_argument("--height", type=int, default=128)
    sb.add_argument("--grid", type=int, default=96)
    sb.add_argument("--tex-size", type=int, default=512)
    sb.add_argument("--codec", choices=("vp9", "av1"), default="vp9")
    sb.add_argument("--crf", type=int, default=28)
    sb.add_argument("--hwaccel", default="auto")
    sb.add_argument("--assist", action="store_true")
    sb.set_defaults(fn=cmd_bench)

    args = p.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
