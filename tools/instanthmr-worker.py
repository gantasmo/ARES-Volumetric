#!/usr/bin/env python3
"""
Persistent real-time InstantHMR MHR 3D human body reconstruction, 360-degree turnaround
color fusion, and blendshape-driven face scan worker for ARES PC Studio.

Loads `instanthmr-nano.onnx` + `mhr-body.onnx` (exact same 18,439-vertex MHR topology as
SAM 3D Body, located in sibling `SA3_onDevice/dist/vision-models/instanthmr` or `INSTANTHMR_DIR`).

Because MHR vertex indices (0..18,438) are anatomically fixed across every pose and yaw:
  - A 360-degree body turnaround scan accumulates visibility-weighted RGB per vertex across
    all 8 yaw sectors (front, sides, back) without ever confusing front vs back.
  - During live realtime reconstruction, front-facing unoccluded vertices sample the LIVE
    2.5D camera feed while unseen/back vertices seamlessly fall back to the 360-degree
    canonical scan — conforming to the actor turning around in realtime with zero double-face
    or double-backside artifacts.
  - A headset-off face scan (from paired phone or Quest) accumulates high-detail RGB onto
    the canonical MHR face region and is paired with live head-frame facial blendshapes
    (jawOpen, blink, smile, browRaise) so facial motion stays alive when talking or emoting.

Protocol (newline-delimited JSON over stdin/stdout):
  1) Live realtime body (default action = "realtime_body"):
     Request:  {"action": "realtime_body", "jpg_b64": "...", "focal": 680.0,
                "flip_x": false, "use_scan": true, "face_override": false,
                "enable_blendshapes": true, "jaw_open": 0.0, "blink": 0.0,
                "smile": 0.0, "brow_raise": 0.0, "format": "arm2"}
     Response: {"ok": true, "vCount": 18439, "iCount": ..., "yawDeg": ...,
                "scanCoveragePct": ..., "hasFaceScan": ..., "ms": 24.1, "bin_b64": "..."}
               ARM2 binary layout:
               [u32 magic 0x324D5241 'ARM2'][u32 vCount][u32 iCount][u32 flags]
               [f32 x,y,z * vCount (OpenCV camera space)]
               [u8 r,g,b,a * vCount]
               [u32 * iCount]

  2) 360-degree body turnaround scan frame:
     Request:  {"action": "scan_body_frame", "jpg_b64": "...", "focal": 680.0,
                "flip_x": false, "source": "quest"|"phone"}
     Response: {"ok": true, "frames": N, "yawDeg": ..., "sector": 0..7,
                "coveredSectors": [bool x 8], "coveragePct": ..., "vertexCoveragePct": ..., "ms": ...}

  3) Face scan frame (headset-off phone or close-up Quest):
     Request:  {"action": "scan_face_frame", "jpg_b64": "...", "focal": 680.0,
                "flip_x": false, "source": "phone"|"quest"}
     Response: {"ok": true, "faceFrames": N, "faceCoveragePct": ..., "hasBlendshapes": true, "ms": ...}

  4) Scan status / reset:
     Request:  {"action": "scan_status"} or {"action": "scan_reset", "kind": "body"|"face"|"all"}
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
from PIL import Image, ImageOps

ARM2_MAGIC = 0x324D5241  # 'ARM2' little-endian
ARAV_MAGIC = 0x56415241  # 'ARAV' little-endian (rigged 16-bone 360° volumetric self-avatar)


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


def default_profile_path():
    here = os.path.dirname(os.path.abspath(__file__))
    ares_root = os.path.normpath(os.path.join(here, ".."))
    out_dir = os.path.join(ares_root, "captures", "studio-scans")
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, "active-profile.npz")


def compute_vertex_normals(verts: np.ndarray, faces_tri: np.ndarray, outward_sign: float = 1.0) -> np.ndarray:
    v0 = verts[faces_tri[:, 0]]
    v1 = verts[faces_tri[:, 1]]
    v2 = verts[faces_tri[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0) * outward_sign
    vn = np.zeros_like(verts, dtype=np.float32)
    np.add.at(vn, faces_tri[:, 0], fn)
    np.add.at(vn, faces_tri[:, 1], fn)
    np.add.at(vn, faces_tri[:, 2], fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    vn /= np.maximum(lens, 1e-6)
    return vn


def build_canonical_rig_info(rest_verts: np.ndarray, faces_tri: np.ndarray):
    """Derive anatomical masks, outward normal sign, yaw landmarks, and procedural facial
    blendshape basis deltas directly from the canonical MHR rest-pose mesh."""
    v_count = rest_verts.shape[0]
    center = rest_verts.mean(axis=0)
    raw_n = compute_vertex_normals(rest_verts, faces_tri, 1.0)
    outward_sign = 1.0 if float(np.mean(np.sum((rest_verts - center) * raw_n, axis=1))) >= 0.0 else -1.0
    rest_n = raw_n * outward_sign

    # In OpenCV/MHR camera space, -Y is up (head is at y_min, feet at y_max).
    y = rest_verts[:, 1]
    x = rest_verts[:, 0]
    z = rest_verts[:, 2]
    y_min = float(y.min())
    y_max = float(y.max())
    height = max(y_max - y_min, 0.5)
    y_norm = (y - y_min) / height  # 0 = top of head, 1 = soles of feet

    # Detect canonical forward Z sign from feet (toes protrude forward from ankles)
    foot_mask = y_norm > 0.94
    ankle_mask = (y_norm > 0.87) & (y_norm <= 0.92)
    if np.any(foot_mask) and np.any(ankle_mask):
        fwd_z = 1.0 if float(z[foot_mask].mean() - z[ankle_mask].mean()) >= 0.0 else -1.0
    else:
        fwd_z = -1.0

    # Shoulder clusters for stable 360-degree yaw estimation (upper torso: y_norm 0.16..0.28)
    upper_torso = (y_norm >= 0.16) & (y_norm <= 0.28)
    left_sh = np.where(upper_torso & (x < -0.10))[0]
    right_sh = np.where(upper_torso & (x > 0.10))[0]
    if left_sh.size < 10 or right_sh.size < 10:
        left_sh = np.where(x < -0.08)[0]
        right_sh = np.where(x > 0.08)[0]

    # Head & face anatomical masks
    head_mask = y_norm <= 0.135
    head_indices = np.where(head_mask)[0]
    head_center = rest_verts[head_indices].mean(axis=0) if head_indices.size > 0 else np.zeros(3, dtype=np.float32)

    # Rigid cranium (back/top of head) for fast Kabsch head-frame alignment
    cranium_mask = (y_norm <= 0.095) & (((z - head_center[2]) * fwd_z) <= 0.02)
    cranium_idx = np.where(cranium_mask)[0]
    if cranium_idx.size > 240:
        step = max(1, cranium_idx.size // 200)
        cranium_idx = cranium_idx[::step]
    elif cranium_idx.size < 12:
        cranium_idx = head_indices[::max(1, head_indices.size // 120)]

    # Relative head coordinates:
    #   hy in [0, 1] from top of head (0) to chin/neck (1)
    #   hx in metres from midline
    #   hz_fwd > 0 toward front of face
    head_h = max(0.135 * height, 0.18)
    hy = (y - y_min) / head_h
    hx = x - head_center[0]
    hz_fwd = (z - head_center[2]) * fwd_z
    n_fwd = rest_n[:, 2] * fwd_z

    # Face mask: front hemisphere of the head
    face_mask = head_mask & (hz_fwd > 0.01) & (n_fwd > 0.15) & (np.abs(hx) < 0.095)

    # Upper-face headset occlusion mask (forehead, brows, eyes, nose bridge, upper cheeks)
    # Smooth weight [0..1] so scanned face blends cleanly into live jaw/neck when wearing Quest 3
    upper_face_w = np.zeros(v_count, dtype=np.float32)
    if np.any(face_mask):
        # Vertical band: hy from 0.18 (hairline) to 0.72 (upper lip / cheeks)
        wy = np.clip((hy - 0.14) / 0.12, 0.0, 1.0) * np.clip((0.78 - hy) / 0.16, 0.0, 1.0)
        wx = np.clip((0.092 - np.abs(hx)) / 0.025, 0.0, 1.0)
        wf = np.clip((n_fwd - 0.15) / 0.35, 0.0, 1.0)
        upper_face_w = (face_mask.astype(np.float32) * wy * wx * wf).astype(np.float32)

    # Procedural facial blendshape basis deltas in canonical MHR rest space (metres):
    #   1. jaw_open: drops lower jaw/chin & lower lip along +Y (down in OpenCV) and slightly back
    #   2. blink: closes upper eyelid down and lower eyelid slightly up around both eye sockets
    #   3. smile: lifts mouth corners upward (-Y) and outward (|X|) + gentle cheek lift
    #   4. brow_raise: lifts brow ridge upward (-Y)
    jaw_delta = np.zeros((v_count, 3), dtype=np.float32)
    blink_delta = np.zeros((v_count, 3), dtype=np.float32)
    smile_delta = np.zeros((v_count, 3), dtype=np.float32)
    brow_delta = np.zeros((v_count, 3), dtype=np.float32)

    if np.any(face_mask):
        # Jaw & lower mouth: hy in [0.68, 1.02], centered horizontally
        jaw_w = (
            face_mask.astype(np.float32)
            * np.clip((hy - 0.66) / 0.10, 0.0, 1.0)
            * np.clip((1.05 - hy) / 0.10, 0.0, 1.0)
            * np.exp(-((hx / 0.055) ** 2))
        )
        # +Y is down in OpenCV space
        jaw_delta[:, 1] = 0.022 * jaw_w
        jaw_delta[:, 2] = -0.006 * fwd_z * jaw_w

        # Eyes: left/right sockets around hx = +/-0.032m, hy = 0.46
        eye_x = np.exp(-(((np.abs(hx) - 0.032) / 0.017) ** 2))
        upper_lid = np.exp(-(((hy - 0.43) / 0.035) ** 2)) * eye_x * face_mask
        lower_lid = np.exp(-(((hy - 0.49) / 0.030) ** 2)) * eye_x * face_mask
        blink_delta[:, 1] = (0.0075 * upper_lid - 0.0025 * lower_lid).astype(np.float32)

        # Smile: mouth corners around hx = +/-0.028m, hy = 0.72
        corner_w = (
            face_mask.astype(np.float32)
            * np.exp(-(((np.abs(hx) - 0.028) / 0.018) ** 2))
            * np.exp(-(((hy - 0.72) / 0.075) ** 2))
        )
        smile_delta[:, 0] = (np.sign(hx) * 0.007 * corner_w).astype(np.float32)
        smile_delta[:, 1] = (-0.009 * corner_w).astype(np.float32)
        smile_delta[:, 2] = (-0.003 * fwd_z * corner_w).astype(np.float32)

        # Brow raise: hy = 0.34, |hx| in [0.01, 0.055]
        brow_w = (
            face_mask.astype(np.float32)
            * np.exp(-(((hy - 0.34) / 0.045) ** 2))
            * np.exp(-(((np.abs(hx) - 0.030) / 0.024) ** 2))
        )
        brow_delta[:, 1] = (-0.007 * brow_w).astype(np.float32)

    # Precompute 1-ring adjacency pairs for fast color hole filling
    edge_a = np.concatenate([faces_tri[:, 0], faces_tri[:, 1], faces_tri[:, 2]])
    edge_b = np.concatenate([faces_tri[:, 1], faces_tri[:, 2], faces_tri[:, 0]])

    return {
        "outward_sign": outward_sign,
        "fwd_z": fwd_z,
        "rest_verts": rest_verts.astype(np.float32),
        "left_sh": left_sh,
        "right_sh": right_sh,
        "cranium_idx": cranium_idx,
        "cranium_rest_centered": (rest_verts[cranium_idx] - rest_verts[cranium_idx].mean(axis=0)).astype(np.float32),
        "face_mask": face_mask,
        "upper_face_w": upper_face_w,
        "jaw_delta": jaw_delta,
        "blink_delta": blink_delta,
        "smile_delta": smile_delta,
        "brow_delta": brow_delta,
        "edge_a": edge_a,
        "edge_b": edge_b,
    }


def estimate_yaw_deg(verts_cam: np.ndarray, rig: dict) -> float:
    """Estimate subject yaw in [0, 360) degrees from canonical left/right shoulder clusters."""
    p_l = verts_cam[rig["left_sh"]].mean(axis=0)
    p_r = verts_cam[rig["right_sh"]].mean(axis=0)
    dx = float(p_r[0] - p_l[0])
    dz = float(p_r[2] - p_l[2])
    return (math.degrees(math.atan2(dz, dx)) + 360.0) % 360.0


def estimate_head_rotation(verts_cam: np.ndarray, rig: dict) -> np.ndarray:
    """Fast 3x3 rigid rotation matrix from canonical rest head to current posed head."""
    idx = rig["cranium_idx"]
    P = rig["cranium_rest_centered"]
    Q = verts_cam[idx]
    Q_c = Q - Q.mean(axis=0)
    H = P.T @ Q_c
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    return R.astype(np.float32)


def project_and_sample(verts_cam: np.ndarray, normals: np.ndarray, rgb_img: np.ndarray, focal: float):
    """Project vertices into rgb_img (H, W, 3), run fast quarter-res z-buffer occlusion test,
    and return (sampled_rgb [N,3] float32 0..255, cos_angle [N], visible_mask [N] bool)."""
    h, w = rgb_img.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    z = verts_cam[:, 2]
    valid_z = z > 0.15
    safe_z = np.where(valid_z, z, 1.0)
    u = focal * (verts_cam[:, 0] / safe_z) + cx
    v = focal * (verts_cam[:, 1] / safe_z) + cy

    in_bounds = valid_z & (u >= 1.0) & (u < w - 1.0) & (v >= 1.0) & (v < h - 1.0)

    # View direction from vertex toward camera at origin
    v_norm = np.linalg.norm(verts_cam, axis=1, keepdims=True)
    view_dir = -verts_cam / np.maximum(v_norm, 1e-5)
    cos_angle = np.sum(normals * view_dir, axis=1)

    # Fast quarter-resolution z-buffer for self-occlusion rejection
    scale = 4
    zw = max(16, (w + scale - 1) // scale)
    zh = max(16, (h + scale - 1) // scale)
    zbuf = np.full((zh, zw), np.inf, dtype=np.float32)

    ib_idx = np.where(in_bounds)[0]
    if ib_idx.size > 0:
        qx = np.clip((u[ib_idx] / scale).astype(np.int32), 0, zw - 1)
        qy = np.clip((v[ib_idx] / scale).astype(np.int32), 0, zh - 1)
        np.minimum.at(zbuf, (qy, qx), z[ib_idx])
        # 3x3 min filter to prevent cracks between sparse projected vertices
        zpad = np.pad(zbuf, 1, mode="edge")
        zmin = np.minimum.reduce([
            zpad[:-2, :-2], zpad[:-2, 1:-1], zpad[:-2, 2:],
            zpad[1:-1, :-2], zpad[1:-1, 1:-1], zpad[1:-1, 2:],
            zpad[2:, :-2], zpad[2:, 1:-1], zpad[2:, 2:],
        ])
        near_z = zmin[qy, qx]
        unoccluded_sub = z[ib_idx] <= (near_z + 0.055)
        unoccluded = np.zeros(verts_cam.shape[0], dtype=bool)
        unoccluded[ib_idx] = unoccluded_sub
    else:
        unoccluded = np.zeros(verts_cam.shape[0], dtype=bool)

    visible = in_bounds & unoccluded & (cos_angle > 0.18)

    # Bilinear-ish nearest sample (fast & crisp)
    ui = np.clip(np.rint(u).astype(np.int32), 0, w - 1)
    vi = np.clip(np.rint(v).astype(np.int32), 0, h - 1)
    sampled_rgb = rgb_img[vi, ui].astype(np.float32)
    return sampled_rgb, cos_angle, visible


class ScanAppearanceBank:
    """Stores canonical 360-degree body colors and headset-off face scan colors per MHR vertex."""

    def __init__(self, v_count: int, rig: dict, profile_path: str):
        self.v_count = v_count
        self.rig = rig
        self.profile_path = profile_path
        self.reset("all", save=False)
        self.load()

    def reset(self, kind: str = "all", save: bool = True):
        if kind in ("body", "all"):
            self.body_rgb_sum = np.zeros((self.v_count, 3), dtype=np.float32)
            self.body_w_sum = np.zeros(self.v_count, dtype=np.float32)
            self.body_filled = np.full((self.v_count, 3), 135.0, dtype=np.float32)
            self.body_frames = 0
            self.covered_sectors = [False] * 8
        if kind in ("face", "all"):
            self.face_rgb_sum = np.zeros((self.v_count, 3), dtype=np.float32)
            self.face_w_sum = np.zeros(self.v_count, dtype=np.float32)
            self.face_filled = np.full((self.v_count, 3), 180.0, dtype=np.float32)
            self.face_frames = 0
        if save:
            self.save()

    def _fill_colors(self, rgb_sum: np.ndarray, w_sum: np.ndarray, fallback: tuple):
        has = w_sum > 1e-4
        out = np.empty((self.v_count, 3), dtype=np.float32)
        if not np.any(has):
            out[:] = fallback
            return out
        mean_col = (rgb_sum[has] / w_sum[has, None]).mean(axis=0)
        out[:] = mean_col
        out[has] = rgb_sum[has] / w_sum[has, None]

        # Diffuse known colors along mesh edges for up to 10 hops to fill unseen creases cleanly
        known = has.copy()
        ea = self.rig["edge_a"]
        eb = self.rig["edge_b"]
        for _ in range(10):
            if np.all(known):
                break
            acc = np.zeros((self.v_count, 3), dtype=np.float32)
            cnt = np.zeros(self.v_count, dtype=np.float32)
            m1 = known[ea] & (~known[eb])
            if np.any(m1):
                np.add.at(acc, eb[m1], out[ea[m1]])
                np.add.at(cnt, eb[m1], 1.0)
            m2 = known[eb] & (~known[ea])
            if np.any(m2):
                np.add.at(acc, ea[m2], out[eb[m2]])
                np.add.at(cnt, ea[m2], 1.0)
            upd = cnt > 0
            if not np.any(upd):
                break
            out[upd] = acc[upd] / cnt[upd, None]
            known[upd] = True
        return np.clip(out, 0.0, 255.0)

    def accumulate_body(self, verts_cam: np.ndarray, normals: np.ndarray, rgb_img: np.ndarray, focal: float):
        sampled, cos_angle, visible = project_and_sample(verts_cam, normals, rgb_img, focal)
        w = np.where(visible, np.power(np.clip((cos_angle - 0.18) / 0.82, 0.0, 1.0), 1.6), 0.0).astype(np.float32)
        self.body_rgb_sum += sampled * w[:, None]
        self.body_w_sum += w
        self.body_frames += 1

        yaw_deg = estimate_yaw_deg(verts_cam, self.rig)
        sector = int(((yaw_deg + 22.5) % 360.0) // 45.0)
        self.covered_sectors[sector] = True
        self.body_filled = self._fill_colors(self.body_rgb_sum, self.body_w_sum, (128.0, 148.0, 160.0))
        self.save()
        return yaw_deg, sector

    def accumulate_face(self, verts_cam: np.ndarray, normals: np.ndarray, rgb_img: np.ndarray, focal: float):
        sampled, cos_angle, visible = project_and_sample(verts_cam, normals, rgb_img, focal)
        fm = self.rig["face_mask"]
        w = np.where(visible & fm, np.power(np.clip((cos_angle - 0.15) / 0.85, 0.0, 1.0), 1.4), 0.0).astype(np.float32)
        self.face_rgb_sum += sampled * w[:, None]
        self.face_w_sum += w
        self.face_frames += 1
        self.face_filled = self._fill_colors(self.face_rgb_sum, self.face_w_sum, (195.0, 165.0, 148.0))
        self.save()

    def status(self):
        v_cov = float(np.mean(self.body_w_sum > 1e-4) * 100.0)
        fm = self.rig["face_mask"]
        f_cov = float(np.mean(self.face_w_sum[fm] > 1e-4) * 100.0) if np.any(fm) else 0.0
        sec_cov = sum(1 for s in self.covered_sectors if s)
        return {
            "bodyFrames": self.body_frames,
            "coveredSectors": list(self.covered_sectors),
            "sectorsCount": sec_cov,
            "coveragePct": round(sec_cov * 12.5, 1),
            "vertexCoveragePct": round(v_cov, 1),
            "faceFrames": self.face_frames,
            "faceCoveragePct": round(f_cov, 1),
            "hasBodyScan": self.body_frames > 0,
            "hasFaceScan": self.face_frames > 0 and f_cov > 15.0,
            "hasBlendshapes": True,
        }

    def save(self):
        try:
            np.savez_compressed(
                self.profile_path,
                body_rgb_sum=self.body_rgb_sum,
                body_w_sum=self.body_w_sum,
                face_rgb_sum=self.face_rgb_sum,
                face_w_sum=self.face_w_sum,
                body_frames=np.int32(self.body_frames),
                face_frames=np.int32(self.face_frames),
                covered_sectors=np.array(self.covered_sectors, dtype=np.bool_),
            )
        except Exception:
            pass

    def load(self):
        if not os.path.isfile(self.profile_path):
            return
        try:
            d = np.load(self.profile_path)
            if d["body_rgb_sum"].shape == (self.v_count, 3):
                self.body_rgb_sum = d["body_rgb_sum"].astype(np.float32)
                self.body_w_sum = d["body_w_sum"].astype(np.float32)
                self.face_rgb_sum = d["face_rgb_sum"].astype(np.float32)
                self.face_w_sum = d["face_w_sum"].astype(np.float32)
                self.body_frames = int(d["body_frames"])
                self.face_frames = int(d["face_frames"])
                self.covered_sectors = [bool(x) for x in d["covered_sectors"].tolist()]
                if self.body_frames > 0:
                    self.body_filled = self._fill_colors(self.body_rgb_sum, self.body_w_sum, (128.0, 148.0, 160.0))
                if self.face_frames > 0:
                    self.face_filled = self._fill_colors(self.face_rgb_sum, self.face_w_sum, (195.0, 165.0, 148.0))
        except Exception:
            pass


def build_rigged_avatar_arav(rest_verts_cv: np.ndarray, faces: np.ndarray, colors_rgb: np.ndarray) -> bytes:
    """Export the 18,439-vertex canonical MHR mesh + 360-degree scanned colors + 16-bone LBS
    skinning weights in Unity +Y-up, +Z-forward metres (feet at y = 0) with guaranteed outward normals."""
    # Proper 180-deg rotation around X (det = +1): OpenCV (x right, y down, z away; face toward -z)
    # -> Unity (+x right, +y up, +z forward; face toward +z) WITHOUT mirroring or flipping winding!
    v = rest_verts_cv.copy().astype(np.float32)
    v[:, 1] = -v[:, 1]
    v[:, 2] = -v[:, 2]
    y_min = float(v[:, 1].min())
    y_max = float(v[:, 1].max())
    H = max(y_max - y_min, 1.0)
    cx = float(np.median(v[:, 0]))
    cz = float(np.median(v[:, 2]))
    v[:, 0] -= cx
    v[:, 1] -= y_min
    v[:, 2] -= cz

    # Guarantee toes/face point strictly along +Z (Unity forward) using feet vs ankles invariant
    foot_m = v[:, 1] < 0.06 * H
    ankle_m = (v[:, 1] >= 0.08 * H) & (v[:, 1] <= 0.13 * H)
    if np.any(foot_m) and np.any(ankle_m):
        if float(v[foot_m, 2].mean() - v[ankle_m, 2].mean()) < 0.0:
            # Rotate 180 deg around Y (det = +1) so face & toes point +Z
            v[:, 0] = -v[:, 0]
            v[:, 2] = -v[:, 2]

    # Guarantee outward-facing Unity clockwise winding (left-handed: cross(v1-v0, v2-v0) points outward)
    faces_tri = faces.astype(np.uint32).reshape(-1, 3).copy()
    if faces_tri.shape[0] > 0:
        center = v.mean(axis=0)
        fv0 = v[faces_tri[:, 0]]
        fv1 = v[faces_tri[:, 1]]
        fv2 = v[faces_tri[:, 2]]
        # In Unity left-handed coords, front-facing (CW) triangle normal is cross(v1-v0, v2-v0)
        fn = np.cross(fv1 - fv0, fv2 - fv0)
        tri_c = (fv0 + fv1 + fv2) * (1.0 / 3.0)
        if float(np.mean(np.sum((tri_c - center) * fn, axis=1))) < 0.0:
            faces_tri = faces_tri[:, [0, 2, 1]].copy()
    faces_out = faces_tri.reshape(-1)

    # Canonical 16-bone skeleton (pivots + endpoints) scaled to exact rest-mesh height H:
    # 0:Pelvis, 1:Spine, 2:Chest, 3:Head,
    # 4:LUArm, 5:LForearm, 6:LHand, 7:RUArm, 8:RForearm, 9:RHand,
    # 10:LThigh, 11:LShin, 12:LFoot, 13:RThigh, 14:RShin, 15:RFoot
    sh_y = 0.815 * H
    hip_y = 0.525 * H
    knee_y = 0.285 * H
    ankle_y = 0.055 * H
    sh_x = 0.115 * H
    elbow_x = 0.265 * H
    wrist_x = 0.405 * H
    hand_x = 0.485 * H
    hip_x = 0.060 * H

    # Detect actual arm span from rest pose (T-pose vs A-pose)
    arm_mask = (v[:, 1] > 0.55 * H) & (np.abs(v[:, 0]) > 0.14 * H)
    if np.any(arm_mask):
        max_ax = float(np.percentile(np.abs(v[arm_mask, 0]), 98))
        arm_y_tip = float(np.median(v[arm_mask & (np.abs(v[:, 0]) > max_ax * 0.82), 1]))
        wrist_x = max(0.28 * H, max_ax * 0.86)
        elbow_x = 0.5 * (sh_x + wrist_x)
        hand_x = max_ax
        elbow_y = 0.5 * (sh_y + arm_y_tip)
        wrist_y = arm_y_tip
    else:
        elbow_y = sh_y
        wrist_y = sh_y

    pivots = np.array([
        [0.0,      hip_y,       0.0],     # 0 Pelvis
        [0.0,      0.62 * H,    0.0],     # 1 Spine
        [0.0,      0.74 * H,    0.0],     # 2 Chest
        [0.0,      0.865 * H,   0.0],     # 3 Head
        [-sh_x,    sh_y,        0.0],     # 4 LUpperArm
        [-elbow_x, elbow_y,     0.0],     # 5 LForearm
        [-wrist_x, wrist_y,     0.0],     # 6 LHand
        [sh_x,     sh_y,        0.0],     # 7 RUpperArm
        [elbow_x,  elbow_y,     0.0],     # 8 RForearm
        [wrist_x,  wrist_y,     0.0],     # 9 RHand
        [-hip_x,   hip_y,       0.0],     # 10 LThigh
        [-hip_x,   knee_y,      0.0],     # 11 LShin
        [-hip_x,   ankle_y,     0.0],     # 12 LFoot
        [hip_x,    hip_y,       0.0],     # 13 RThigh
        [hip_x,    knee_y,      0.0],     # 14 RShin
        [hip_x,    ankle_y,     0.0],     # 15 RFoot
    ], dtype=np.float32)

    ends = np.array([
        [0.0,      0.62 * H,    0.0],     # 0 Pelvis
        [0.0,      0.74 * H,    0.0],     # 1 Spine
        [0.0,      0.865 * H,   0.0],     # 2 Chest
        [0.0,      0.99 * H,    0.0],     # 3 Head
        [-elbow_x, elbow_y,     0.0],     # 4 LUpperArm
        [-wrist_x, wrist_y,     0.0],     # 5 LForearm
        [-hand_x,  wrist_y,     0.0],     # 6 LHand
        [elbow_x,  elbow_y,     0.0],     # 7 RUpperArm
        [wrist_x,  wrist_y,     0.0],     # 8 RForearm
        [hand_x,   wrist_y,     0.0],     # 9 RHand
        [-hip_x,   knee_y,      0.0],     # 10 LThigh
        [-hip_x,   ankle_y,     0.0],     # 11 LShin
        [-hip_x,   0.01 * H,    0.08 * H],# 12 LFoot
        [hip_x,    knee_y,      0.0],     # 13 RThigh
        [hip_x,    ankle_y,     0.0],     # 14 RShin
        [hip_x,    0.01 * H,    0.08 * H],# 15 RFoot
    ], dtype=np.float32)

    # Compute point-to-segment distance for all 16 bones with anatomical side gating
    n = v.shape[0]
    dists = np.full((n, 16), 1e6, dtype=np.float32)
    is_left = v[:, 0] < 0.015
    is_right = v[:, 0] > -0.015
    below_hips = v[:, 1] < (hip_y + 0.05 * H)
    above_hips = v[:, 1] >= (hip_y - 0.04 * H)

    for b in range(16):
        a = pivots[b]
        ab = ends[b] - a
        ab2 = max(float(np.dot(ab, ab)), 1e-6)
        t = np.clip(np.sum((v - a) * ab, axis=1) / ab2, 0.0, 1.0)
        proj = a + t[:, None] * ab
        d = np.linalg.norm(v - proj, axis=1)
        if b in (4, 5, 6):
            d = np.where(is_left & above_hips, d, 1e6)
        elif b in (7, 8, 9):
            d = np.where(is_right & above_hips, d, 1e6)
        elif b in (10, 11, 12):
            d = np.where((v[:, 0] <= 0.01) & below_hips, d, 1e6)
        elif b in (13, 14, 15):
            d = np.where((v[:, 0] >= -0.01) & below_hips, d, 1e6)
        dists[:, b] = d

    # Pick 2 closest bones per vertex and compute smooth softmax weights
    order = np.argsort(dists, axis=1)
    b0 = order[:, 0].astype(np.uint8)
    b1 = order[:, 1].astype(np.uint8)
    d0 = dists[np.arange(n), b0]
    d1 = dists[np.arange(n), b1]
    sigma = 0.045 * H
    w0_raw = np.exp(-d0 / sigma)
    w1_raw = np.exp(-d1 / sigma)
    w0 = np.clip(w0_raw / np.maximum(w0_raw + w1_raw, 1e-6), 0.0, 1.0)
    w0_u8 = np.rint(w0 * 255.0).astype(np.uint8)

    skin = np.stack([b0, b1, w0_u8, np.zeros(n, dtype=np.uint8)], axis=1).astype(np.uint8)
    rgba = np.empty((n, 4), dtype=np.uint8)
    rgba[:, :3] = np.clip(colors_rgb, 0.0, 255.0).astype(np.uint8)
    rgba[:, 3] = 255

    header = struct.pack("<IIII", ARAV_MAGIC, n, int(faces_out.size), 16)
    return header + pivots.tobytes() + ends.tobytes() + v.tobytes() + rgba.tobytes() + skin.tobytes() + faces_out.tobytes()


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
    faces_tri = faces.reshape(-1, 3) if faces.size >= 3 else np.zeros((0, 3), dtype=np.uint32)
    faces_bytes = faces.tobytes()
    i_count = int(faces.size)

    # Probe canonical rest-pose vertices from zero inputs to build anatomical masks & blendshapes
    mhr_in = body_sess.get_inputs()[0]
    shape_in = body_sess.get_inputs()[1]
    mhr_dim = int(mhr_in.shape[-1]) if isinstance(mhr_in.shape[-1], int) else 204
    shape_dim = int(shape_in.shape[-1]) if isinstance(shape_in.shape[-1], int) else 45
    _, rest_v = body_sess.run(
        None,
        {
            mhr_in.name: np.zeros((1, mhr_dim), dtype=np.float32),
            shape_in.name: np.zeros((1, shape_dim), dtype=np.float32),
        },
    )
    rest_verts = rest_v[0].astype(np.float32)
    v_count = int(rest_verts.shape[0])
    rig = build_canonical_rig_info(rest_verts, faces_tri)
    bank = ScanAppearanceBank(v_count, rig, default_profile_path())

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    def infer_image(jpg_bytes: bytes, focal_opt, bbox_opt, flip_x: bool = False):
        im = Image.open(io.BytesIO(jpg_bytes)).convert("RGB")
        if flip_x:
            im = ImageOps.mirror(im)
        w, h = im.size
        focal = float(focal_opt or (1.05 * math.hypot(w, h)))
        if bbox_opt and len(bbox_opt) == 4:
            x1, y1, x2, y2 = [float(v) for v in bbox_opt]
        else:
            box_h = h * 0.84
            box_w = min(w * 0.65, box_h * 0.72)
            x1, y1 = (w - box_w) * 0.5, (h - box_h) * 0.5
            x2, y2 = x1 + box_w, y1 + box_h

        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        size = max(x2 - x1, y2 - y1, 32.0)
        side = size * 1.2
        half = side * 0.5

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
        arr = ((arr - mean) / std)[None, ...]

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
            {mhr_in.name: mhr_params, shape_in.name: shape_params},
        )
        verts_cam = (vertices[0] + cam_trans[0][None, :]).astype(np.float32)
        rgb_np = np.asarray(im, dtype=np.uint8)
        normals = compute_vertex_normals(verts_cam, faces_tri, rig["outward_sign"])
        return verts_cam, normals, rgb_np, focal

    sys.stdout.write(json.dumps({
        "ready": True,
        "providers": providers,
        "imageSize": img_size,
        "vertices": v_count,
        "faces": i_count // 3,
        "modelDir": model_dir,
        "scanStatus": bank.status(),
    }) + "\n")
    sys.stdout.flush()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        t0 = time.perf_counter()
        try:
            req = json.loads(line)
            action = (req.get("action") or "realtime_body").lower()

            if action == "scan_status":
                sys.stdout.write(json.dumps({"ok": True, **bank.status()}) + "\n")
                sys.stdout.flush()
                continue

            if action == "scan_reset":
                bank.reset(req.get("kind") or "all", save=True)
                sys.stdout.write(json.dumps({"ok": True, **bank.status()}) + "\n")
                sys.stdout.flush()
                continue

            if action == "export_avatar":
                st = bank.status()
                cols = bank.body_filled.copy()
                if st["hasFaceScan"]:
                    ufw = rig["upper_face_w"][:, None]
                    cols = ufw * bank.face_filled + (1.0 - ufw) * cols
                arav = build_rigged_avatar_arav(rest_verts, faces, cols)
                sys.stdout.write(json.dumps({
                    "ok": True,
                    "vCount": v_count,
                    "iCount": i_count,
                    "bytes": len(arav),
                    "bin_b64": base64.b64encode(arav).decode("ascii"),
                    **st,
                }) + "\n")
                sys.stdout.flush()
                continue

            jpg = base64.b64decode(req["jpg_b64"])
            flip_x = bool(req.get("flip_x", False))
            verts_cam, normals, rgb_np, focal = infer_image(jpg, req.get("focal"), req.get("bbox"), flip_x=flip_x)

            if action == "scan_body_frame":
                # Quality gate: reject close hands, crouching, or heavily clipped frames so they never
                # smear garbage onto the 360-degree avatar texture!
                z_med = float(np.median(verts_cam[:, 2]))
                y_span = float(verts_cam[:, 1].max() - verts_cam[:, 1].min())
                h_img, w_img = rgb_np.shape[:2]
                safe_z = np.maximum(verts_cam[:, 2], 0.2)
                u_proj = focal * (verts_cam[:, 0] / safe_z) + w_img * 0.5
                v_proj = focal * (verts_cam[:, 1] / safe_z) + h_img * 0.5
                in_frac = float(np.mean((u_proj >= 4) & (u_proj < w_img - 4) & (v_proj >= 4) & (v_proj < h_img - 4)))

                skip_reason = None
                if z_med < 1.05:
                    skip_reason = "Too close — step back from camera"
                elif y_span < 1.10:
                    skip_reason = "Stand up straight (crouched/partial body skipped)"
                elif in_frac < 0.72:
                    skip_reason = "Step back — keep full body in frame"

                if skip_reason is not None:
                    ms = (time.perf_counter() - t0) * 1000.0
                    sys.stdout.write(json.dumps({
                        "ok": True,
                        "skipped": True,
                        "reason": skip_reason,
                        "ms": round(ms, 1),
                        **bank.status(),
                    }) + "\n")
                    sys.stdout.flush()
                    continue

                yaw_deg, sector = bank.accumulate_body(verts_cam, normals, rgb_np, focal)
                ms = (time.perf_counter() - t0) * 1000.0
                sys.stdout.write(json.dumps({
                    "ok": True,
                    "skipped": False,
                    "yawDeg": round(yaw_deg, 1),
                    "sector": sector,
                    "ms": round(ms, 1),
                    **bank.status(),
                }) + "\n")
                sys.stdout.flush()
                continue

            if action == "scan_face_frame":
                bank.accumulate_face(verts_cam, normals, rgb_np, focal)
                ms = (time.perf_counter() - t0) * 1000.0
                sys.stdout.write(json.dumps({
                    "ok": True,
                    "ms": round(ms, 1),
                    **bank.status(),
                }) + "\n")
                sys.stdout.flush()
                continue

            # Default: realtime_body — live 2.5D view + 360-degree canonical scan + optional facial blendshapes
            use_scan = bool(req.get("use_scan", True))
            enable_bs = bool(req.get("enable_blendshapes", True))
            face_override = bool(req.get("face_override", False)) and enable_bs
            jaw_open = float(np.clip(float(req.get("jaw_open", 0.0) or 0.0), 0.0, 1.0))
            blink = float(np.clip(float(req.get("blink", 0.0) or 0.0), 0.0, 1.0))
            smile = float(np.clip(float(req.get("smile", 0.0) or 0.0), 0.0, 1.0))
            brow_raise = float(np.clip(float(req.get("brow_raise", 0.0) or 0.0), 0.0, 1.0))
            out_fmt = (req.get("format") or "arm2").lower()

            # Apply live head-frame facial blendshapes when enabled and any weight is non-zero
            if enable_bs and (jaw_open > 1e-3 or blink > 1e-3 or smile > 1e-3 or brow_raise > 1e-3):
                local_disp = (
                    jaw_open * rig["jaw_delta"]
                    + blink * rig["blink_delta"]
                    + smile * rig["smile_delta"]
                    + brow_raise * rig["brow_delta"]
                )
                r_head = estimate_head_rotation(verts_cam, rig)
                verts_cam = verts_cam + (local_disp @ r_head.T)

            # Realtime view-dependent color fusion:
            #   Visible vertices right now -> LIVE camera pixels
            #   Unseen / turned-away vertices -> canonical 360-degree scanned colors (anatomically locked!)
            sampled_rgb, cos_angle, visible = project_and_sample(verts_cam, normals, rgb_np, focal)
            has_body = use_scan and bank.body_frames > 0
            st = bank.status()
            has_face = use_scan and st["hasFaceScan"]

            if has_body:
                live_alpha = np.where(visible, np.clip((cos_angle - 0.18) / 0.42, 0.0, 1.0), 0.0).astype(np.float32)
                colors_rgb = live_alpha[:, None] * sampled_rgb + (1.0 - live_alpha[:, None]) * bank.body_filled
            else:
                # Even before a 360 scan, paint live front camera + soft neutral shaded back
                live_alpha = np.where(visible, np.clip((cos_angle - 0.15) / 0.35, 0.0, 1.0), 0.0).astype(np.float32)
                fallback_col = np.array([115.0, 155.0, 175.0], dtype=np.float32)
                colors_rgb = live_alpha[:, None] * sampled_rgb + (1.0 - live_alpha[:, None]) * fallback_col

            # Headset-off face scan override (ONLY when facial blendshapes are enabled):
            # Replaces headset-occluded upper face with scanned face while jaw/mouth/eyes deform live.
            if face_override and has_face:
                ufw = rig["upper_face_w"][:, None]
                colors_rgb = ufw * bank.face_filled + (1.0 - ufw) * colors_rgb

            colors_rgba = np.empty((v_count, 4), dtype=np.uint8)
            colors_rgba[:, :3] = np.clip(colors_rgb, 0.0, 255.0).astype(np.uint8)
            colors_rgba[:, 3] = 255

            yaw_deg = estimate_yaw_deg(verts_cam, rig)
            flags = (1 if has_body else 0) | (2 if (face_override and has_face) else 0) | (4 if enable_bs else 0)

            if out_fmt == "v1":
                header = struct.pack("<II", v_count, i_count)
                payload = header + verts_cam.tobytes() + faces_bytes
            else:
                header = struct.pack("<IIII", ARM2_MAGIC, v_count, i_count, flags)
                payload = header + verts_cam.tobytes() + colors_rgba.tobytes() + faces_bytes

            ms = (time.perf_counter() - t0) * 1000.0
            sys.stdout.write(json.dumps({
                "ok": True,
                "vCount": v_count,
                "iCount": i_count,
                "yawDeg": round(yaw_deg, 1),
                "scanCoveragePct": st["coveragePct"],
                "hasFaceScan": st["hasFaceScan"],
                "ms": round(ms, 1),
                "bin_b64": base64.b64encode(payload).decode("ascii"),
            }) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"ok": False, "error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
