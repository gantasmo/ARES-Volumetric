// Runs unchanged in Node and in a browser. The browser runner maps node:zlib to fflate.
import { inflateSync } from 'node:zlib';
import { muxClip, encodePNG, decodedMeshToFrame, simplifierReady, decimateFrame } from '@ares/encoder';
import { Demuxer, decodeGeometryBlock, meshoptReady, crc32 } from '@ares/core';
import { reconstruct, renderSurface, imageMetrics } from './surface.mjs';
import { reconstructMultiple } from './multiview.mjs';
import { reconstructFused } from './fuse.mjs';

export function rgbPng(image) {
  const rgba = new Uint8Array(image.width*image.height*4);
  for (let i=0;i<image.width*image.height;i++) { rgba.set(image.rgb.subarray(i*3,i*3+3),i*4); rgba[i*4+3]=255; }
  return encodePNG(rgba,image.width,image.height);
}

/** Decoder for the exact RGBA8/filter-0/noninterlaced PNG subset our writer emits.
 * Intentionally rejects other PNG layouts; not a general image importer.
 */
export function readOwnAtlas(bytes) {
  const b = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const view = new DataView(b.buffer, b.byteOffset, b.byteLength);
  const u32 = o => view.getUint32(o);
  if (b.length<8 || ![137,80,78,71,13,10,26,10].every((v,i)=>b[i]===v)) throw new Error('Invalid PNG signature');
  let width=0,height=0,ended=false; const data=[];
  for (let o=8;o<b.length;) {
    if (o+12>b.length) throw new Error('Truncated PNG');
    const n=u32(o), type=String.fromCharCode(b[o+4],b[o+5],b[o+6],b[o+7]), end=o+8+n;
    if (end+4>b.length || crc32(b,o+4,end)!==u32(end)) throw new Error('PNG chunk CRC/length');
    if (type==='IHDR') {
      if (width || n!==13 || b[o+16]!==8 || b[o+17]!==6 || b[o+18] || b[o+19] || b[o+20]) throw new Error('Unsupported PNG layout');
      width=u32(o+8); height=u32(o+12);
      if (!width || !height || width>4096 || height>4096) throw new Error('Invalid PNG dimensions');
    } else if (type==='IDAT') data.push(b.subarray(o+8,end));
    else if (type==='IEND') { ended=true; break; }
    o=end+4;
  }
  if (!ended || !width || !data.length) throw new Error('Incomplete PNG');
  const joined=new Uint8Array(data.reduce((s,d)=>s+d.length,0));
  data.reduce((o,d)=>(joined.set(d,o),o+d.length),0);
  const stride=width*4+1, raw=inflateSync(joined,{maxOutputLength:stride*height});
  if (raw.length!==stride*height) throw new Error('PNG scanline size');
  const rgb=new Uint8Array(width*height*3);
  for (let y=0;y<height;y++) {
    if (raw[y*stride]!==0) throw new Error('Unsupported PNG filter');
    for (let x=0;x<width;x++) rgb.set(raw.subarray(y*stride+1+x*4,y*stride+4+x*4),(y*width+x)*3);
  }
  return {rgb,width,height};
}

export async function runExperiment(views, options={}) {
  const { bits=14, ratio=1 }=options;
  if (!Number.isInteger(bits) || bits<8 || bits>16 || !Number.isFinite(ratio) || ratio<=0 || ratio>1) throw new Error('Invalid bits or simplification ratio');
  const mode=options.mode??'single';
  if(!['single','multi','fused'].includes(mode))throw new Error('mode must be single, multi or fused');
  const started=performance.now(), result=({single:reconstruct,multi:reconstructMultiple,fused:reconstructFused})[mode](views,options), reconstructed=performance.now();
  const sourceAtlas=result.atlas??result.reference;
  const method={multi:'multiview-surface-v1',single:'calibrated-plane-sweep-surface-v0',fused:'fused-surface-atlas-v1'}[mode];
  let frame=result.frame;
  if (ratio<1) { await simplifierReady(); frame=decimateFrame(frame,ratio); }
  const png=rgbPng(sourceAtlas);
  const meta={title:'ARES native reconstruction',method,trainingViews:result.stats.trainingViews.join(',')};
  if (result.stats.worldUp) meta['world.up']=result.stats.worldUp.map(n=>Number(n.toFixed(6))).join(',');
  const bytes=await muxClip({ fps:1, gopLength:1, frames:[frame], quantBitsPos:bits,
    texture:{png,width:sourceAtlas.width,height:sourceAtlas.height},
    meta });
  const encoded=performance.now();
  await meshoptReady();
  const file=Demuxer.parse(bytes), chunk=Demuxer.chunkAt(file,file.gopIndex[0]);
  const decoded=decodeGeometryBlock(Demuxer.geometryBlocks(file,chunk)[0].data);
  const decodedFrame=decodedMeshToFrame(decoded,chunk.gopAabb,file.superblock.quantBitsPos,file.superblock.normalEncoding);
  const storedAtlas=Demuxer.textureAtlas(file), atlas=readOwnAtlas(storedAtlas.bytes);
  const decodedAt=performance.now(), renders=[], metrics=[];
  for (const view of views.filter(v=>v.split==='test')) {
    const pre=renderSurface(frame,sourceAtlas,view), t0=performance.now();
    const post=renderSurface(decodedFrame,atlas,view), t1=performance.now();
    metrics.push({id:view.id,beforeEncoding:imageMetrics(pre,view),decodedAres:imageMetrics(post,view),cpuReferenceRenderMs:t1-t0});
    renders.push({id:view.id,...post});
  }
  return {bytes,renders,result,decodedFrame,report:{schema:'ares-reconstruction-experiment-v1',method,
    parameters:{near:options.near??(views.some(v=>v.depthRange)?'per-view':1),far:options.far??(views.some(v=>v.depthRange)?'per-view':4),planes:options.planes??96,step:options.step??4,patch:options.patch??1,maxCost:options.maxCost??0.001,minVariance:options.minVariance??0.00002,maxDepthJump:options.maxDepthJump??0.12,bits,ratio,reference:result.reference.id,cost:options.cost??'ssd',uniqueness:options.uniqueness??1,subpixel:!!options.subpixel,bestK:options.bestK??2},
    sourceImages:views.map(v=>({id:v.id,split:v.split,width:v.width,height:v.height})),...result.stats,
    multiview:mode!=='single'?{maxReferences:options.maxReferences??(mode==='fused'?16:6),supportLimit:options.supportLimit??6,consistency:options.consistency??(mode==='fused'?0.02:0.04),supportMode:options.supportMode??(mode==='fused'?'baseline':'nearest')}:null,
    encodedVertices:decoded.vertexCount,encodedTriangles:decoded.indexCount/3,aresBytes:bytes.length,atlasBytes:storedAtlas.bytes.length,
    decodedGeometryBytes:decoded.positionsQ.byteLength+(decoded.uvsQ?.byteLength??0)+(decoded.normalsQ?.byteLength??0)+decoded.indices.byteLength,
    timingsMs:{reconstruction:reconstructed-started,simplifyAndEncode:encoded-reconstructed,decodeIncludingWasmReady:decodedAt-encoded},
    heldOut:metrics,evaluationScope:{representation:'Observed opaque surface patches',renderer:'CPU reference rasterizer',comparison:'Native surface configurations',background:'Black outside reconstructed coverage'}}};
}
