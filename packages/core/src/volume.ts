import { MeshoptDecoder } from 'meshoptimizer';
import { ByteReader, AresParseError } from './bytes.js';
import { crc32 } from './format.js';

/** RGBA8 lattice, x fastest, then y, then z. Density = expm1(A/255 * log1p(densityMax)).
 * Lattice endpoints coincide with the GOP AABB endpoints; RGB is display-referred. */
export interface VoxelVolume {
  dimensions: [number, number, number];
  densityMax: number;
  rgba: Uint8Array;
}

export function validateVolume(volume: VoxelVolume): void {
  if (volume.dimensions.length !== 3 || !volume.dimensions.every(n => Number.isInteger(n) && n >= 2 && n <= 256))
    throw new AresParseError('Volume dimensions must be in 2..256');
  if (!Number.isFinite(volume.densityMax) || volume.densityMax <= 0 || volume.densityMax > 1e6)
    throw new AresParseError('Invalid maximum volume density');
  if (volume.rgba.length !== volume.dimensions.reduce((a,b)=>a*b,1)*4)
    throw new AresParseError('Incorrect volume sample count');
}

/** Requires meshoptReady(), as with the other synchronous geometry decoders. */
export function decodeVolumeBlock(block: Uint8Array): VoxelVolume {
  const r = new ByteReader(block);
  if (r.fourcc() !== 'VOL1') throw new AresParseError('Unsupported volume block');
  const dimensions: [number,number,number] = [r.u16(),r.u16(),r.u16()];
  if (r.u16() !== 0) throw new AresParseError('Unsupported volume flags');
  const densityMax = r.f32(), count = r.u32(), checksum = r.u32(), size = r.u32();
  if (!dimensions.every(n=>n>=2&&n<=256) || count !== dimensions.reduce((a,b)=>a*b,1)*4 || size !== r.remaining)
    throw new AresParseError('Invalid volume block dimensions or length');
  if (!Number.isFinite(densityMax) || densityMax<=0 || densityMax>1e6) throw new AresParseError('Invalid volume density');
  const rgba = new Uint8Array(count);
  MeshoptDecoder.decodeVertexBuffer(rgba,count/4,4,r.bytes(size));
  if (crc32(rgba)!==checksum) throw new AresParseError('Volume sample CRC mismatch');
  return {dimensions,densityMax,rgba};
}
