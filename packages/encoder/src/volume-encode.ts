import { MeshoptEncoder } from 'meshoptimizer';
import { ByteWriter, crc32, validateVolume, type VoxelVolume } from '@ares/core';

export async function encodeVolumeBlock(volume: VoxelVolume): Promise<Uint8Array> {
  validateVolume(volume);
  await MeshoptEncoder.ready;
  const coded=MeshoptEncoder.encodeVertexBuffer(volume.rgba,volume.rgba.length/4,4);
  const w=new ByteWriter(28+coded.length);
  w.fourcc('VOL1');for(const n of volume.dimensions)w.u16(n);
  w.u16(0).f32(volume.densityMax).u32(volume.rgba.length).u32(crc32(volume.rgba)).u32(coded.length).bytes(coded);
  return w.finish();
}
