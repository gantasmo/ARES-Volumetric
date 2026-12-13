#!/usr/bin/env python3
"""
Persistent real-time InstantHMR MHR 3D human body reconstruction worker for ARES PC Studio.

Loads `instanthmr-nano.onnx` + `mhr-body.onnx` (exact same 18,439-vertex MHR topology as
SAM 3D Body, located in sibling `SA3_onDevice/dist/vision-models/instanthmr` or `INSTANTHMR_DIR`).

Protocol (newline-delimited JSON over stdin/stdout):
  Request:  {"jpg_b64": "...", "focal": 680.0, "bbox": [x1,y1,x2,y2]?}
  Response: {"ok": true, "vCount": 18439, "iCount": ..., "bin_b64": "...", "ms": 22.4}
            where bin_b64 decodes to:
            [uint32 vCount][uint32 iCount][float32 x,y,z * vCount (OpenCV camera space)][uint32 * iCount]
"""
import base64
import io
import json
import math
import os
import struct
import sys
import time

import numpy as np
from PIL import Image


def find_model_dir():
    env = os.environ.get("INSTANTHMR_DIR")
    if env and os.path.isfile(os.path.join(env, "instanthmr-nano.onnx")):
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    ares_root = os.path.normpath(os.path.join(here, ".."))
    dev_root = os.path.normpath(os.path.join(ares_root, ".."))
    candidates = [
        os.path.join(ares_root, "models", "instanthmr"),
        os.path.join(dev_root, "SA3_onDevice", "dist", "vision-models", "instanthmr"),
    ]
    for c in candidates:
        if os.path.isfile(os.path.join(c, "instanthmr-nano.onnx")) and os.path.isfile(os.path.join(c, "mhr-body.onnx")):
            return c
    return None


def main():
    model_dir = find_model_dir()
    if not model_dir:
        sys.stdout.write(json.dumps({"ready": False, "error": "instanthmr-nano.onnx / mhr-body.onnx not found"}) + "\n")
        sys.stdout.flush()
        sys.exit(1)

    try:
        import onnxruntime as ort
    except Exception as e:
        sys.stdout.write(json.dumps({"ready": False, "error": f"onnxruntime unavailable: {e}"}) + "\n")
        sys.stdout.flush()
        sys.exit(1)

    avail = ort.get_available_providers()
    providers = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if p in avail]
    if not providers:
        providers = ["CPUExecutionProvider"]

    net_path = os.path.join(model_dir, "instanthmr-nano.onnx")
    body_path = os.path.join(model_dir, "mhr-body.onnx")
    net_sess = ort.InferenceSession(net_path, providers=providers)
    body_sess = ort.InferenceSession(body_path, providers=providers)

    meta = net_sess.get_modelmeta().custom_metadata_map or {}
    img_size = int(meta.get("image_size", "288"))

    body_meta = body_sess.get_modelmeta().custom_metadata_map or {}
    faces_b64 = body_meta.get("mesh_faces", "")
    if faces_b64:
        faces = np.frombuffer(base64.b64decode(faces_b64), dtype=np.uint32).copy()
    else:
        faces = np.zeros((0,), dtype=np.uint32)
    faces_bytes = faces.tobytes()
    i_count = int(faces.size)

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    sys.stdout.write(json.dumps({
        "ready": True,
        "providers": providers,
        "imageSize": img_size,
        "faces": i_count // 3,
        "modelDir": model_dir,
    }) + "\n")
    sys.stdout.flush()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        t0 = time.perf_counter()
        try:
            req = json.loads(line)
            jpg = base64.b64decode(req["jpg_b64"])
            im = Image.open(io.BytesIO(jpg)).convert("RGB")
            w, h = im.size
            focal = float(req.get("focal") or (1.05 * math.hypot(w, h)))
            bbox = req.get("bbox")
            if bbox and len(bbox) == 4:
                x1, y1, x2, y2 = [float(v) for v in bbox]
            else:
                # Default centered person box covering middle 78% of frame height
                box_h = h * 0.84
                box_w = min(w * 0.65, box_h * 0.72)
                x1, y1 = (w - box_w) * 0.5, (h - box_h) * 0.5
                x2, y2 = x1 + box_w, y1 + box_h

            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            size = max(x2 - x1, y2 - y1, 32.0)
            side = size * 1.2
            half = side * 0.5

            # Square 1.2x crop padded with black outside image bounds
            crop_img = Image.new("RGB", (img_size, img_size), (0, 0, 0))
            left = int(round(cx - half))
            top = int(round(cy - half))
            side_i = max(1, int(round(side)))
            patch = Image.new("RGB", (side_i, side_i), (0, 0, 0))
            sx0 = max(0, left)
            sy0 = max(0, top)
            sx1 = min(w, left + side_i)
            sy1 = min(h, top + side_i)
            if sx1 > sx0 and sy1 > sy0:
                sub = im.crop((sx0, sy0, sx1, sy1))
                patch.paste(sub, (sx0 - left, sy0 - top))
            crop_img = patch.resize((img_size, img_size), Image.BILINEAR)

            arr = np.asarray(crop_img, dtype=np.float32) / 255.0
            arr = np.transpose(arr, (2, 0, 1))
            arr = ((arr - mean) / std)[None, ...]  # (1, 3, S, S)

            cliff = np.array([[
                math.atan((cx - w * 0.5) / max(focal, 1.0)),
                math.atan((cy - h * 0.5) / max(focal, 1.0)),
                size / max(focal, 1.0),
            ]], dtype=np.float32)

            mhr_params, shape_params, cam_trans, _ = net_sess.run(
                None,
                {"image": arr, "cliff_cond": cliff},
            )
            _, vertices = body_sess.run(
                None,
                {"mhr_params": mhr_params, "shape_params": shape_params},
            )
            verts_cam = (vertices[0] + cam_trans[0][None, :]).astype(np.float32)
            v_count = int(verts_cam.shape[0])
            header = struct.pack("<II", v_count, i_count)
            payload = header + verts_cam.tobytes() + faces_bytes
            ms = (time.perf_counter() - t0) * 1000.0
            sys.stdout.write(json.dumps({
                "ok": True,
                "vCount": v_count,
                "iCount": i_count,
                "ms": round(ms, 1),
                "bin_b64": base64.b64encode(payload).decode("ascii"),
            }) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"ok": False, "error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
