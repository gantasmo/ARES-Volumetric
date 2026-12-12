/**
 * Multi-device camera calibration & clock sync for direct-to-ARES volumetric video capture
 * (Quest 3 + paired Snapdragon phone over nLode).
 *
 * Conventions:
 * - ARES world space: right-handed, +X right, +Y up, -Z forward, metres.
 * - Camera local space (OpenCV pinhole): +X right, +Y down, +Z forward along optical axis.
 * - A `CameraPose` carries camera-to-world rotation `R_c2w` (row-major 3x3 mapping camera-local
 *   OpenCV vectors into ARES world) and world-space camera centre `position` [x, y, z] in metres.
 *   Thus: X_world = position + R_c2w * X_cam, and X_cam = R_c2w^T * (X_world - position).
 */

export type Vec3 = [number, number, number];
export type Mat3 = [number, number, number, number, number, number, number, number, number];

export interface CameraIntrinsics {
  width: number;
  height: number;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
}

export interface CameraPose {
  /** Row-major 3x3 camera-to-world rotation (OpenCV camera axes -> ARES +Y-up right-handed world). */
  R_c2w: Mat3;
  /** Camera optical centre in ARES world coordinates (metres). */
  position: Vec3;
}

export interface CalibratedCamera {
  id: string;
  intrinsics: CameraIntrinsics;
  pose: CameraPose;
}

function sub(a: Vec3, b: Vec3): Vec3 { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function add(a: Vec3, b: Vec3): Vec3 { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function scale(a: Vec3, s: number): Vec3 { return [a[0] * s, a[1] * s, a[2] * s]; }
function dot(a: Vec3, b: Vec3): number { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function norm(a: Vec3): Vec3 {
  const l = Math.hypot(a[0], a[1], a[2]);
  if (!(l > 1e-12)) throw new Error("degenerate vector in camera calibration");
  return [a[0] / l, a[1] / l, a[2] / l];
}

export function mat3MulVec(R: Mat3, v: Vec3): Vec3 {
  return [
    R[0] * v[0] + R[1] * v[1] + R[2] * v[2],
    R[3] * v[0] + R[4] * v[1] + R[5] * v[2],
    R[6] * v[0] + R[7] * v[1] + R[8] * v[2],
  ];
}

export function mat3MulTransposeVec(R: Mat3, v: Vec3): Vec3 {
  return [
    R[0] * v[0] + R[3] * v[1] + R[6] * v[2],
    R[1] * v[0] + R[4] * v[1] + R[7] * v[2],
    R[2] * v[0] + R[5] * v[1] + R[8] * v[2],
  ];
}

/** Transform a camera-space OpenCV point (x right, y down, z forward) into ARES world coordinates. */
export function camToWorld(pose: CameraPose, pCam: Vec3): Vec3 {
  const r = mat3MulVec(pose.R_c2w, pCam);
  return [pose.position[0] + r[0], pose.position[1] + r[1], pose.position[2] + r[2]];
}

/** Transform an ARES world point into OpenCV camera space. */
export function worldToCam(pose: CameraPose, pWorld: Vec3): Vec3 {
  return mat3MulTransposeVec(pose.R_c2w, sub(pWorld, pose.position));
}

/** Project an ARES world point to camera pixel coordinates [u, v, z], or null if behind the camera. */
export function projectToCamera(cam: CalibratedCamera, pWorld: Vec3): [number, number, number] | null {
  const q = worldToCam(cam.pose, pWorld);
  if (!(q[2] > 1e-5)) return null;
  const { fx, fy, cx, cy } = cam.intrinsics;
  return [fx * (q[0] / q[2]) + cx, fy * (q[1] / q[2]) + cy, q[2]];
}

/** Unproject pixel (u, v) at metric depth `z` (metres) to ARES world coordinates. */
export function unprojectFromCamera(cam: CalibratedCamera, u: number, v: number, z: number): Vec3 {
  const { fx, fy, cx, cy } = cam.intrinsics;
  return camToWorld(cam.pose, [((u - cx) * z) / fx, ((v - cy) * z) / fy, z]);
}

/**
 * Convert a Unity/Quest `GetCameraPose()` (left-handed world: +X right, +Y up, +Z forward;
 * quaternion `[qx, qy, qz, qw]`) into an ARES right-handed +Y-up `CameraPose` with OpenCV
 * camera axes (+x right, +y down, +z forward).
 *
 * World flip Unity -> ARES: `(x, y, z) -> (x, y, -z)` (flips handedness to right-handed +Y up).
 */
export function unityPoseToAresCamera(position: Vec3, quatXYZW: [number, number, number, number]): CameraPose {
  const [qx, qy, qz, qw] = quatXYZW;
  const l = Math.hypot(qx, qy, qz, qw) || 1;
  const x = qx / l, y = qy / l, z = qz / l, w = qw / l;
  // Unity camera local axes in Unity world: right (+X), up (+Y), forward (+Z).
  const r00 = 1 - 2 * (y * y + z * z), r01 = 2 * (x * y - w * z), r02 = 2 * (x * z + w * y);
  const r10 = 2 * (x * y + w * z), r11 = 1 - 2 * (x * x + z * z), r12 = 2 * (y * z - w * x);
  const r20 = 2 * (x * z - w * y), r21 = 2 * (y * z + w * x), r22 = 1 - 2 * (x * x + y * y);
  // Apply world Z-flip (x, y, -z) to columns, and negate camera Y (Unity +Y up -> OpenCV +Y down):
  //   col0 (cam +X right)   = [ r00,  r10, -r20]
  //   col1 (cam +Y down)    = [-r01, -r11,  r21]
  //   col2 (cam +Z forward) = [ r02,  r12, -r22]
  // Verify det(R_c2w) = +1 (proper rotation: world flip det -1 times cam Y-flip det -1 = +1).
  return {
    R_c2w: [
      r00, -r01, r02,
      r10, -r11, r12,
      -r20, r21, -r22,
    ],
    position: [position[0], position[1], -position[2]],
  };
}

/**
 * Derive MRUK cropped pinhole intrinsics from Quest 3 full-sensor values (docs/headset-capture.md §3.3/§10).
 * Defaults match the measured Quest 3 left/right 1728x1728 sensor values.
 */
export function questSensorIntrinsics(
  outWidth: number,
  outHeight: number,
  sensor: { sensorW: number; sensorH: number; fx: number; fy: number; cx: number; cy: number } = {
    sensorW: 1728, sensorH: 1728, fx: 1168.3, fy: 1168.3, cx: 870.95, cy: 861.0,
  },
): CameraIntrinsics {
  const rx = outWidth / sensor.sensorW, ry = outHeight / sensor.sensorH;
  const rMax = Math.max(rx, ry);
  const gx = rx / rMax, gy = ry / rMax;
  const ox = (sensor.sensorW * (1 - gx)) / 2;
  const oy = (sensor.sensorH * (1 - gy)) / 2;
  const s = outWidth / (sensor.sensorW * gx);
  return {
    width: outWidth,
    height: outHeight,
    fx: sensor.fx * s,
    fy: sensor.fy * s,
    cx: (sensor.cx - ox) * s,
    cy: (sensor.cy - oy) * s,
  };
}

export interface ScreenTagCorners {
  /** Top-left, top-right, bottom-right, bottom-left 3D corners of the phone's calibration tag in ARES world (metres). */
  topLeft: Vec3;
  topRight: Vec3;
  bottomRight: Vec3;
  bottomLeft: Vec3;
  /**
   * Optional offset of the phone's active camera lens relative to the tag centre, expressed in
   * screen-tag local axes: +x = screen right, +y = screen down, +z = out the back of the phone
   * (rear camera looks along +z; front selfie camera uses `cameraFacesScreen: true` looking along -z).
   */
  lensOffsetMeters?: Vec3;
  /** True for the front (selfie) camera facing out of the screen; false (default) for the rear main camera. */
  cameraFacesScreen?: boolean;
}

export interface ScreenTagResult {
  pose: CameraPose;
  /** Measured physical width and height of the observed tag in metres (sanity check against phone spec). */
  observedSizeMeters: [number, number];
  /** Planarity / orthogonality RMS error in metres (close to 0 for a clean calibration). */
  rmsErrorMeters: number;
}

/**
 * 1-second zero-checkerboard co-calibration: recover a paired phone's exact 6-DoF camera pose in
 * Quest's metric ARES world from the four 3D corners of a calibration marker displayed on the phone
 * screen and observed by Quest stereo/depth.
 *
 * When the phone sits on a stand with its screen briefly visible to the headset (or held up once
 * before moving to its tripod angle if tracked by phone IMU/VIO), this gives an immediate metric
 * camera pose without running COLMAP.
 */
export function solvePhonePoseFromScreenTag(tag: ScreenTagCorners): ScreenTagResult {
  const { topLeft: tl, topRight: tr, bottomRight: br, bottomLeft: bl } = tag;
  // Average top & bottom horizontal edges (+X right across screen), left & right vertical edges (+Y down).
  const ex = scale(add(sub(tr, tl), sub(br, bl)), 0.5);
  const ey = scale(add(sub(bl, tl), sub(br, tr)), 0.5);
  const obsW = Math.hypot(ex[0], ex[1], ex[2]);
  const obsH = Math.hypot(ey[0], ey[1], ey[2]);
  if (!(obsW > 1e-4 && obsH > 1e-4)) throw new Error("degenerate screen tag corners");

  // Orthonormal right-handed screen basis: sx right, sy down, sz = sx × sy pointing INTO the phone
  // (i.e., out the rear camera side, matching standard OpenCV camera +Z forward!).
  const sx0 = norm(ex);
  const sz = norm(cross(sx0, ey));
  const sy = norm(cross(sz, sx0));
  const sx = norm(cross(sy, sz));

  const centre: Vec3 = [
    (tl[0] + tr[0] + br[0] + bl[0]) * 0.25,
    (tl[1] + tr[1] + br[1] + bl[1]) * 0.25,
    (tl[2] + tr[2] + br[2] + bl[2]) * 0.25,
  ];

  // Reconstruct ideal planar rectangle corners to measure calibration residual.
  const hw = obsW * 0.5, hh = obsH * 0.5;
  const ideal: Vec3[] = [
    add(add(centre, scale(sx, -hw)), scale(sy, -hh)),
    add(add(centre, scale(sx, hw)), scale(sy, -hh)),
    add(add(centre, scale(sx, hw)), scale(sy, hh)),
    add(add(centre, scale(sx, -hw)), scale(sy, hh)),
  ];
  const obs = [tl, tr, br, bl];
  let sse = 0;
  for (let i = 0; i < 4; i++) {
    const d = sub(obs[i]!, ideal[i]!);
    sse += dot(d, d);
  }
  const rmsErrorMeters = Math.sqrt(sse / 4);

  const off = tag.lensOffsetMeters ?? [0, 0, 0];
  const position = add(add(add(centre, scale(sx, off[0])), scale(sy, off[1])), scale(sz, off[2]));

  // Rear camera looks along +sz with +X = +sx (right), +Y = +sy (down).
  // Front camera looks along -sz with +X = -sx, +Y = +sy (proper rotation, det = +1).
  const cxAxis = tag.cameraFacesScreen ? scale(sx, -1) : sx;
  const cyAxis = sy;
  const czAxis = tag.cameraFacesScreen ? scale(sz, -1) : sz;

  const R_c2w: Mat3 = [
    cxAxis[0], cyAxis[0], czAxis[0],
    cxAxis[1], cyAxis[1], czAxis[1],
    cxAxis[2], cyAxis[2], czAxis[2],
  ];
  return { pose: { R_c2w, position }, observedSizeMeters: [obsW, obsH], rmsErrorMeters };
}

/**
 * NTP-style clock offset tracker for nLode's TCP `ping`/`pong` packets.
 * Tracks `offsetMs = phoneClockMs - questClockMs`, prioritizing the lowest-RTT samples in a sliding
 * window so Wi-Fi jitter spikes never skew multi-camera frame pairing.
 */
export class ClockSync {
  private readonly samples: { rttMs: number; offsetMs: number }[] = [];
  constructor(private readonly windowSize = 16) {}

  /** Record a completed ping/pong exchange: Quest sent at `tSendMs`, phone stamped `tPhoneMs`, Quest received at `tRecvMs`. */
  record(tSendMs: number, tPhoneMs: number, tRecvMs: number): void {
    const rttMs = Math.max(0, tRecvMs - tSendMs);
    const midpoint = tSendMs + rttMs * 0.5;
    const offsetMs = tPhoneMs - midpoint;
    this.samples.push({ rttMs, offsetMs });
    if (this.samples.length > this.windowSize) this.samples.shift();
  }

  /** Best offset estimate (median of the lowest-RTT quarter of samples). */
  get offsetMs(): number {
    if (!this.samples.length) return 0;
    const byRtt = this.samples.slice().sort((a, b) => a.rttMs - b.rttMs);
    const keep = byRtt.slice(0, Math.max(1, Math.ceil(byRtt.length / 4)));
    const offsets = keep.map((s) => s.offsetMs).sort((a, b) => a - b);
    return offsets[offsets.length >> 1]!;
  }

  get minRttMs(): number {
    return this.samples.length ? Math.min(...this.samples.map((s) => s.rttMs)) : Infinity;
  }

  /** Convert a phone timestamp (ms) into the Quest headset's time base (ms). */
  phoneToQuestMs(tPhoneMs: number): number {
    return tPhoneMs - this.offsetMs;
  }
}
