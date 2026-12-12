/**
 * GPU-resident back-to-front Gaussian splat sorter (WebGPU compute, spec §6.8).
 *
 * Computes view-space depths directly from the quantized splat position storage buffer on the GPU,
 * converts IEEE-754 floats to monotonically sortable u32 keys (eliminating CPU readback and
 * min/max reduction passes), and executes a wait-free 2-pass 8-bit LSD radix sort over the top
 * 16 bits of the sortable float key (1 sign + 8 exponent + 7 mantissa bits: ~0.78% relative depth
 * precision across the full perspective frustum).
 *
 * Bleeding-edge WebGPU path (Chrome 144+): when the GPUDevice enables `"subgroups"`, the prefix
 * scan shader uses `enable subgroups;` + `subgroupExclusiveAdd` for register-speed warp scans.
 * On browsers without subgroups (Firefox 145+, Safari 26+), it compiles a bit-identical Blelloch
 * workgroup shared-memory prefix scan automatically.
 */
import type { Aabb } from "./quant.js";
import type { Mat4 } from "./camera.js";

const WG = 256;
const RADIX = 256;

/** Reference CPU implementation of IEEE-754 float32 -> ascending sortable uint32 (used by tests). */
export function floatToSortableU32(z: number): number {
  const f = new Float32Array(1);
  const u = new Uint32Array(f.buffer);
  f[0] = z;
  const bits = u[0]!;
  const mask = (bits & 0x80000000) !== 0 ? 0xffffffff : 0x80000000;
  return (bits ^ mask) >>> 0;
}

/**
 * Pure-JS mirror of the exact 2-pass 8-bit LSD radix sort over `(floatToSortableU32(z) >>> 16)`
 * executed by the WGSL compute shaders, exported for unit verification in Node.
 */
export function radixSortSplatsReference(
  positionsQ: Uint16Array, count: number, aabb: Aabb, invLevels: number, modelView: Mat4,
): Uint32Array {
  const keys = new Uint32Array(count);
  const ids = new Uint32Array(count);
  const sx = (aabb.max[0] - aabb.min[0]) * invLevels;
  const sy = (aabb.max[1] - aabb.min[1]) * invLevels;
  const sz = (aabb.max[2] - aabb.min[2]) * invLevels;
  const vx = modelView[2]!, vy = modelView[6]!, vz = modelView[10]!, vw = modelView[14]!;
  const c0 = vw + vx * aabb.min[0] + vy * aabb.min[1] + vz * aabb.min[2];
  const kx = vx * sx, ky = vy * sy, kz = vz * sz;
  for (let i = 0; i < count; i++) {
    const b = i * 4;
    const z = c0 + positionsQ[b]! * kx + positionsQ[b + 1]! * ky + positionsQ[b + 2]! * kz;
    keys[i] = floatToSortableU32(z);
    ids[i] = i;
  }
  let kIn = keys, vIn = ids;
  let kOut = new Uint32Array(count), vOut = new Uint32Array(count);
  const hist = new Uint32Array(RADIX);
  for (const shift of [16, 24]) {
    hist.fill(0);
    for (let i = 0; i < count; i++) hist[(kIn[i]! >>> shift) & 0xff]!++;
    let acc = 0;
    for (let d = 0; d < RADIX; d++) { const c = hist[d]!; hist[d] = acc; acc += c; }
    for (let i = 0; i < count; i++) {
      const d = (kIn[i]! >>> shift) & 0xff;
      const dst = hist[d]!++;
      kOut[dst] = kIn[i]!;
      vOut[dst] = vIn[i]!;
    }
    [kIn, kOut] = [kOut, kIn];
    [vIn, vOut] = [vOut, vIn];
  }
  return vIn;
}

/** Pass 0: compute view-space depth keys directly from quantized splat positions on the GPU. */
export const KEYS_WGSL = /* wgsl */ `
struct KeyParams {
  // Folded dequant + view row 2: z = c0 + qx*kx + qy*ky + qz*kz
  k : vec4<f32>,   // kx, ky, kz, c0
  count : u32,
  pad0  : u32,
  pad1  : u32,
  pad2  : u32,
};
@group(0) @binding(0) var<uniform> p : KeyParams;
@group(0) @binding(1) var<storage, read> qpos : array<u32>;
@group(0) @binding(2) var<storage, read_write> keysOut : array<u32>;
@group(0) @binding(3) var<storage, read_write> valsOut : array<u32>;

@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if (i >= p.count) { return; }
  let a = qpos[i * 2u];
  let b = qpos[i * 2u + 1u];
  let qx = f32(a & 0xffffu);
  let qy = f32((a >> 16u) & 0xffffu);
  let qz = f32(b & 0xffffu);
  let z = p.k.w + qx * p.k.x + qy * p.k.y + qz * p.k.z;
  let bits = bitcast<u32>(z);
  let mask = select(0x80000000u, 0xffffffffu, (bits & 0x80000000u) != 0u);
  keysOut[i] = bits ^ mask;
  valsOut[i] = i;
}
`;

/** Pass 1 (per radix digit): compute per-tile 256-bin histogram in digit-major layout. */
export const HISTOGRAM_WGSL = /* wgsl */ `
struct RadixParams {
  count    : u32,
  shift    : u32,
  numTiles : u32,
  pad      : u32,
};
@group(0) @binding(0) var<uniform> p : RadixParams;
@group(0) @binding(1) var<storage, read> keysIn : array<u32>;
@group(0) @binding(2) var<storage, read_write> tileHists : array<u32>;

var<workgroup> localHist : array<atomic<u32>, ${RADIX}>;

@compute @workgroup_size(${WG})
fn main(
  @builtin(workgroup_id) wid3 : vec3<u32>,
  @builtin(local_invocation_index) lid : u32,
) {
  let wid = wid3.x;
  atomicStore(&localHist[lid], 0u);
  workgroupBarrier();

  let gid = wid * ${WG}u + lid;
  if (gid < p.count) {
    let digit = (keysIn[gid] >> p.shift) & 0xffu;
    atomicAdd(&localHist[digit], 1u);
  }
  workgroupBarrier();

  // Digit-major storage: one contiguous exclusive prefix scan yields exact global scatter offsets.
  tileHists[lid * p.numTiles + wid] = atomicLoad(&localHist[lid]);
}
`;

/**
 * Pass 2: Workgroup exclusive prefix scan (256 elements/block) writing per-block sums to `blockSums`.
 * Generates either the Chrome 144+ `enable subgroups;` fast path or a portable Blelloch shared-memory
 * scan for Firefox 145+ / Safari 26+.
 */
export function buildScanBlockWgsl(useSubgroups: boolean): string {
  if (useSubgroups) {
    return /* wgsl */ `
enable subgroups;

struct ScanParams { len : u32, pad0 : u32, pad1 : u32, pad2 : u32 };
@group(0) @binding(0) var<uniform> p : ScanParams;
@group(0) @binding(1) var<storage, read_write> data : array<u32>;
@group(0) @binding(2) var<storage, read_write> blockSums : array<u32>;

// Worst-case subgroup size is 4 => at most 256 / 4 = 64 subgroups per workgroup.
var<workgroup> sgTotals : array<u32, 64>;

@compute @workgroup_size(${WG})
fn main(
  @builtin(workgroup_id) wid3 : vec3<u32>,
  @builtin(subgroup_id) sgId : u32,
  @builtin(subgroup_invocation_id) lane : u32,
  @builtin(subgroup_size) sgSize : u32,
) {
  let wid = wid3.x;
  // Use (sgId, lane) directly instead of local_invocation_index: WGSL guarantees no fixed mapping
  // between lid and subgroup indices, whereas (sgId * sgSize + lane) is a bijection onto 0..255
  // for every power-of-2 subgroup size in [4, 128] and strictly matches subgroupExclusiveAdd order.
  let pos = sgId * sgSize + lane;
  let idx = wid * ${WG}u + pos;
  let val = select(0u, data[idx], idx < p.len);

  // Register-speed intra-subgroup exclusive scan.
  let sgOff = subgroupExclusiveAdd(val);
  let numSg = ${WG}u / sgSize;
  if (lane == sgSize - 1u) {
    sgTotals[sgId] = sgOff + val;
  }
  workgroupBarrier();

  // Subgroup 0 lane 0 scans the tiny subgroup-totals array (2–64 entries) and records the block sum.
  if (sgId == 0u && lane == 0u) {
    var acc = 0u;
    for (var s = 0u; s < numSg; s = s + 1u) {
      let t = sgTotals[s];
      sgTotals[s] = acc;
      acc = acc + t;
    }
    blockSums[wid] = acc;
  }
  workgroupBarrier();

  if (idx < p.len) {
    data[idx] = sgOff + sgTotals[sgId];
  }
}
`;
  }

  return /* wgsl */ `
struct ScanParams { len : u32, pad0 : u32, pad1 : u32, pad2 : u32 };
@group(0) @binding(0) var<uniform> p : ScanParams;
@group(0) @binding(1) var<storage, read_write> data : array<u32>;
@group(0) @binding(2) var<storage, read_write> blockSums : array<u32>;

var<workgroup> temp : array<u32, ${WG}>;

@compute @workgroup_size(${WG})
fn main(
  @builtin(workgroup_id) wid3 : vec3<u32>,
  @builtin(local_invocation_index) lid : u32,
) {
  let wid = wid3.x;
  let idx = wid * ${WG}u + lid;
  temp[lid] = select(0u, data[idx], idx < p.len);
  workgroupBarrier();

  // Blelloch up-sweep (reduce).
  var offset = 1u;
  for (var d = ${WG}u >> 1u; d > 0u; d = d >> 1u) {
    if (lid < d) {
      let ai = offset * (2u * lid + 1u) - 1u;
      let bi = offset * (2u * lid + 2u) - 1u;
      temp[bi] = temp[bi] + temp[ai];
    }
    offset = offset << 1u;
    workgroupBarrier();
  }

  if (lid == 0u) {
    blockSums[wid] = temp[${WG - 1}u];
    temp[${WG - 1}u] = 0u;
  }
  workgroupBarrier();

  // Blelloch down-sweep (exclusive prefix sum).
  for (var d = 1u; d < ${WG}u; d = d << 1u) {
    offset = offset >> 1u;
    if (lid < d) {
      let ai = offset * (2u * lid + 1u) - 1u;
      let bi = offset * (2u * lid + 2u) - 1u;
      let t = temp[ai];
      temp[ai] = temp[bi];
      temp[bi] = temp[bi] + t;
    }
    workgroupBarrier();
  }

  if (idx < p.len) {
    data[idx] = temp[lid];
  }
}
`;
}

/** Add scanned block sums back into each block's elements. */
export const SCAN_ADD_WGSL = /* wgsl */ `
struct ScanParams { len : u32, pad0 : u32, pad1 : u32, pad2 : u32 };
@group(0) @binding(0) var<uniform> p : ScanParams;
@group(0) @binding(1) var<storage, read_write> data : array<u32>;
@group(0) @binding(2) var<storage, read> blockSums : array<u32>;

@compute @workgroup_size(${WG})
fn main(
  @builtin(workgroup_id) wid3 : vec3<u32>,
  @builtin(local_invocation_index) lid : u32,
) {
  let idx = wid3.x * ${WG}u + lid;
  if (idx < p.len) {
    data[idx] = data[idx] + blockSums[wid3.x];
  }
}
`;

/** Pass 3: deterministic, wait-free, stable scatter using scanned digit-major tile offsets. */
export const SCATTER_WGSL = /* wgsl */ `
struct RadixParams {
  count    : u32,
  shift    : u32,
  numTiles : u32,
  pad      : u32,
};
@group(0) @binding(0) var<uniform> p : RadixParams;
@group(0) @binding(1) var<storage, read> keysIn : array<u32>;
@group(0) @binding(2) var<storage, read> valsIn : array<u32>;
@group(0) @binding(3) var<storage, read> tileHists : array<u32>;
@group(0) @binding(4) var<storage, read_write> keysOut : array<u32>;
@group(0) @binding(5) var<storage, read_write> valsOut : array<u32>;

var<workgroup> localDigits : array<u32, ${WG}>;

@compute @workgroup_size(${WG})
fn main(
  @builtin(workgroup_id) wid3 : vec3<u32>,
  @builtin(local_invocation_index) lid : u32,
) {
  let wid = wid3.x;
  let gid = wid * ${WG}u + lid;
  let active = gid < p.count;
  let key = select(0u, keysIn[gid], active);
  let digit = select(0xffffffffu, (key >> p.shift) & 0xffu, active);
  localDigits[lid] = digit;
  workgroupBarrier();

  if (!active) { return; }
  // Stable local rank: count strictly preceding lanes in this tile with the same digit.
  var rank = 0u;
  for (var j = 0u; j < lid; j = j + 1u) {
    if (localDigits[j] == digit) { rank = rank + 1u; }
  }
  let dst = tileHists[digit * p.numTiles + wid] + rank;
  keysOut[dst] = key;
  valsOut[dst] = valsIn[gid];
}
`;

const roundUp16 = (n: number) => (n + 15) & ~15;

export class WebGPUSplatSorter {
  readonly usesSubgroups: boolean;
  private readonly keysPipe: GPUComputePipeline;
  private readonly histPipe: GPUComputePipeline;
  private readonly scanPipe: GPUComputePipeline;
  private readonly addPipe: GPUComputePipeline;
  private readonly scatterPipe: GPUComputePipeline;

  private readonly keyUni: GPUBuffer;
  private readonly radixUni0: GPUBuffer;
  private readonly radixUni1: GPUBuffer;
  private readonly scanUnis: GPUBuffer[] = [];
  private readonly keyData = new Float32Array(8);
  private readonly keyDataU32 = new Uint32Array(this.keyData.buffer);

  private keysA: GPUBuffer | null = null;
  private keysB: GPUBuffer | null = null;
  private valsA: GPUBuffer | null = null;
  private valsB: GPUBuffer | null = null;
  private capElems = 0;

  private histBuf: GPUBuffer | null = null;
  private histCapBins = 0;
  private scanSums: GPUBuffer[] = [];
  private scanSumCaps: number[] = [];

  // View-direction gating (same 1.5° hysteresis as CPU SplatSorter).
  private lastDir: [number, number, number] = [0, 0, 0];
  private lastCount = 0;
  private dirty = true;
  private readonly threshold = Math.cos((1.5 * Math.PI) / 180);

  constructor(private readonly device: GPUDevice, useSubgroups: boolean) {
    this.usesSubgroups = useSubgroups;
    this.keysPipe = device.createComputePipeline({
      layout: "auto",
      compute: { module: device.createShaderModule({ code: KEYS_WGSL }), entryPoint: "main" },
    });
    this.histPipe = device.createComputePipeline({
      layout: "auto",
      compute: { module: device.createShaderModule({ code: HISTOGRAM_WGSL }), entryPoint: "main" },
    });
    this.scanPipe = device.createComputePipeline({
      layout: "auto",
      compute: { module: device.createShaderModule({ code: buildScanBlockWgsl(useSubgroups) }), entryPoint: "main" },
    });
    this.addPipe = device.createComputePipeline({
      layout: "auto",
      compute: { module: device.createShaderModule({ code: SCAN_ADD_WGSL }), entryPoint: "main" },
    });
    this.scatterPipe = device.createComputePipeline({
      layout: "auto",
      compute: { module: device.createShaderModule({ code: SCATTER_WGSL }), entryPoint: "main" },
    });
    this.keyUni = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.radixUni0 = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.radixUni1 = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    for (let lvl = 0; lvl < 4; lvl++) {
      this.scanUnis.push(device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    }
  }

  /** Force a re-sort on the next frame (called when new splats are uploaded or model transform changes). */
  invalidate(): void { this.dirty = true; }

  private ensureBuffers(count: number): number {
    const numTiles = Math.max(1, Math.ceil(count / WG));
    if (count > this.capElems) {
      this.keysA?.destroy(); this.keysB?.destroy(); this.valsA?.destroy(); this.valsB?.destroy();
      this.capElems = Math.max(count, Math.ceil(this.capElems * 1.5), 256);
      const bytes = roundUp16(this.capElems * 4);
      const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
      this.keysA = this.device.createBuffer({ size: bytes, usage });
      this.keysB = this.device.createBuffer({ size: bytes, usage });
      this.valsA = this.device.createBuffer({ size: bytes, usage });
      this.valsB = this.device.createBuffer({ size: bytes, usage });
    }
    const bins = RADIX * numTiles;
    if (bins > this.histCapBins) {
      this.histBuf?.destroy();
      this.histCapBins = Math.max(bins, Math.ceil(this.histCapBins * 1.5), 1024);
      this.histBuf = this.device.createBuffer({
        size: roundUp16(this.histCapBins * 4),
        usage: GPUBufferUsage.STORAGE,
      });
    }
    // Hierarchical block-sum buffers for up to 3 scan levels (covers > 16M splats).
    let len = bins;
    for (let lvl = 0; lvl < 4; lvl++) {
      const blocks = Math.max(1, Math.ceil(len / WG));
      if (!this.scanSums[lvl] || (this.scanSumCaps[lvl] ?? 0) < blocks) {
        this.scanSums[lvl]?.destroy();
        const cap = Math.max(blocks, 256);
        this.scanSumCaps[lvl] = cap;
        this.scanSums[lvl] = this.device.createBuffer({ size: roundUp16(cap * 4), usage: GPUBufferUsage.STORAGE });
      }
      len = blocks;
    }
    return numTiles;
  }

  /** Recursive multi-level exclusive prefix scan in-place on `dataBuf` of length `len`. */
  private encodeScan(encoder: GPUCommandEncoder, dataBuf: GPUBuffer, len: number, level = 0): void {
    const blocks = Math.max(1, Math.ceil(len / WG));
    const sumBuf = this.scanSums[level]!;
    const uni = this.scanUnis[level]!;
    this.device.queue.writeBuffer(uni, 0, new Uint32Array([len, 0, 0, 0]));

    const scanBind = this.device.createBindGroup({
      layout: this.scanPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uni } },
        { binding: 1, resource: { buffer: dataBuf } },
        { binding: 2, resource: { buffer: sumBuf } },
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.scanPipe);
    pass.setBindGroup(0, scanBind);
    pass.dispatchWorkgroups(blocks);
    pass.end();

    if (blocks > 1) {
      this.encodeScan(encoder, sumBuf, blocks, level + 1);
      const addBind = this.device.createBindGroup({
        layout: this.addPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uni } },
          { binding: 1, resource: { buffer: dataBuf } },
          { binding: 2, resource: { buffer: sumBuf } },
        ],
      });
      const addPass = encoder.beginComputePass();
      addPass.setPipeline(this.addPipe);
      addPass.setBindGroup(0, addBind);
      addPass.dispatchWorkgroups(blocks);
      addPass.end();
    }
  }

  /**
   * Encode GPU depth-key generation + 2-pass LSD radix sort directly into `orderOutBuf` inside
   * the caller's command encoder. Skips work automatically when view direction moved < 1.5° and
   * splat positions have not changed. Returns true if a GPU sort pass was encoded.
   */
  encodeSort(
    encoder: GPUCommandEncoder,
    sposBuf: GPUBuffer,
    orderOutBuf: GPUBuffer,
    count: number,
    aabb: Aabb,
    invLevels: number,
    modelView: Mat4,
  ): boolean {
    if (count <= 0) return false;
    const dx = modelView[2]!, dy = modelView[6]!, dz = modelView[10]!;
    const len = Math.hypot(dx, dy, dz) || 1;
    const dir: [number, number, number] = [dx / len, dy / len, dz / len];
    if (!this.dirty && count === this.lastCount &&
        dir[0] * this.lastDir[0] + dir[1] * this.lastDir[1] + dir[2] * this.lastDir[2] > this.threshold) {
      return false;
    }
    this.lastDir = dir;
    this.lastCount = count;
    this.dirty = false;

    const numTiles = this.ensureBuffers(count);
    const sx = (aabb.max[0] - aabb.min[0]) * invLevels;
    const sy = (aabb.max[1] - aabb.min[1]) * invLevels;
    const sz = (aabb.max[2] - aabb.min[2]) * invLevels;
    const vx = modelView[2]!, vy = modelView[6]!, vz = modelView[10]!, vw = modelView[14]!;
    const c0 = vw + vx * aabb.min[0] + vy * aabb.min[1] + vz * aabb.min[2];

    this.keyData[0] = vx * sx;
    this.keyData[1] = vy * sy;
    this.keyData[2] = vz * sz;
    this.keyData[3] = c0;
    this.keyDataU32[4] = count >>> 0;
    this.keyDataU32[5] = 0; this.keyDataU32[6] = 0; this.keyDataU32[7] = 0;
    this.device.queue.writeBuffer(this.keyUni, 0, this.keyData);
    this.device.queue.writeBuffer(this.radixUni0, 0, new Uint32Array([count >>> 0, 16, numTiles >>> 0, 0]));
    this.device.queue.writeBuffer(this.radixUni1, 0, new Uint32Array([count >>> 0, 24, numTiles >>> 0, 0]));

    // Pass 0: build keysA & valsA = [0..count-1].
    const keysBind = this.device.createBindGroup({
      layout: this.keysPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.keyUni } },
        { binding: 1, resource: { buffer: sposBuf } },
        { binding: 2, resource: { buffer: this.keysA! } },
        { binding: 3, resource: { buffer: this.valsA! } },
      ],
    });
    const kp = encoder.beginComputePass();
    kp.setPipeline(this.keysPipe);
    kp.setBindGroup(0, keysBind);
    kp.dispatchWorkgroups(numTiles);
    kp.end();

    // Two 8-bit LSD radix passes: bits [16..23] (A->B), then bits [24..31] (B->orderOutBuf).
    const passes: [GPUBuffer, GPUBuffer, GPUBuffer, GPUBuffer, GPUBuffer][] = [
      [this.radixUni0, this.keysA!, this.valsA!, this.keysB!, this.valsB!],
      [this.radixUni1, this.keysB!, this.valsB!, this.keysA!, orderOutBuf],
    ];
    for (const [rUni, kIn, vIn, kOut, vOut] of passes) {
      const hBind = this.device.createBindGroup({
        layout: this.histPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: rUni } },
          { binding: 1, resource: { buffer: kIn } },
          { binding: 2, resource: { buffer: this.histBuf! } },
        ],
      });
      const hp = encoder.beginComputePass();
      hp.setPipeline(this.histPipe);
      hp.setBindGroup(0, hBind);
      hp.dispatchWorkgroups(numTiles);
      hp.end();

      this.encodeScan(encoder, this.histBuf!, RADIX * numTiles, 0);

      const scBind = this.device.createBindGroup({
        layout: this.scatterPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: rUni } },
          { binding: 1, resource: { buffer: kIn } },
          { binding: 2, resource: { buffer: vIn } },
          { binding: 3, resource: { buffer: this.histBuf! } },
          { binding: 4, resource: { buffer: kOut } },
          { binding: 5, resource: { buffer: vOut } },
        ],
      });
      const sp = encoder.beginComputePass();
      sp.setPipeline(this.scatterPipe);
      sp.setBindGroup(0, scBind);
      sp.dispatchWorkgroups(numTiles);
      sp.end();
    }
    return true;
  }

  dispose(): void {
    this.keysA?.destroy(); this.keysB?.destroy(); this.valsA?.destroy(); this.valsB?.destroy();
    this.histBuf?.destroy();
    for (const b of this.scanSums) b.destroy();
    for (const b of this.scanUnis) b.destroy();
    this.keyUni.destroy(); this.radixUni0.destroy(); this.radixUni1.destroy();
  }
}
