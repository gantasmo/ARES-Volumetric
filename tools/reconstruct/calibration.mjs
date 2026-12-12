import { readFile } from 'node:fs/promises';
import { resolve, dirname, basename, join } from 'node:path';
import { decodeImage, resizeView, undistort, splitViews, hash } from './dataset.mjs';
import { validateViews } from './surface.mjs';

/** Quaternion input is COLMAP wxyz; returned matrix transforms world to camera. */
export function quaternionMatrix(q) {
  if(q.length!==4||!q.every(Number.isFinite))throw new Error('Invalid quaternion');
  const norm=Math.hypot(...q);if(norm<1e-9)throw new Error('Zero quaternion');
  const [w,x,y,z]=q.map(v=>v/norm);
  return [1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)];
}

export function nerfstudioCameras(meta) {
  if(!Array.isArray(meta.frames))throw new Error('transforms.json requires frames');
  return meta.frames.map((f,index)=>{
    const m=f.transform_matrix;
    if(!Array.isArray(m)||m.length!==4||m.some(r=>!Array.isArray(r)||r.length!==4||!r.every(Number.isFinite))||m[3].some((v,i)=>Math.abs(v-(i===3?1:0))>1e-6))throw new Error(`Invalid transform at frame ${index}`);
    const get=k=>f[k]??meta[k],model=get('camera_model')??'OPENCV';
    if(!['OPENCV','OPENCV_FISHEYE','PINHOLE','SIMPLE_PINHOLE'].includes(model))throw new Error(`Unsupported camera model ${model}`);
    const C=m.slice(0,3).map(r=>r[3]);
    const R=Array.from({length:9},(_,i)=>m[i%3][Math.floor(i/3)]*(i<3?1:-1));
    const t=[0,1,2].map(i=>-R.slice(i*3,i*3+3).reduce((s,v,j)=>s+v*C[j],0));
    // COLMAP-derived principal points use pixel corners; internal sampling uses integer centres.
    return {id:String(index),image:f.file_path,width:get('w'),height:get('h'),fx:get('fl_x'),fy:get('fl_y'),cx:get('cx')-.5,cy:get('cy')-.5,R,t,
      distortion:{...Object.fromEntries(['k1','k2','k3','k4','p1','p2'].map(k=>[k,get(k)??0])),model:model==='OPENCV_FISHEYE'?model:'OPENCV'}};
  });
}

export function colmapCameras(camerasText,imagesText) {
  const cameras=new Map();
  for(const line of camerasText.split(/\r?\n/)){
    if(!line.trim()||line.trimStart().startsWith('#'))continue;
    const [id,model,w,h,...params]=line.trim().split(/\s+/),p=params.map(Number);
    let fx,fy,cx,cy,distortion={};
    const lengths={SIMPLE_PINHOLE:3,PINHOLE:4,SIMPLE_RADIAL:4,RADIAL:5,OPENCV:8};
    if(!(model in lengths)||p.length!==lengths[model]||!p.every(Number.isFinite))throw new Error(`Unsupported or invalid COLMAP camera ${model}`);
    if(['SIMPLE_PINHOLE','SIMPLE_RADIAL','RADIAL'].includes(model)){
      [fx,cx,cy]=p;fy=fx;distortion={k1:p[3]??0,k2:p[4]??0};
    }else{[fx,fy,cx,cy]=p;distortion={k1:p[4]??0,k2:p[5]??0,p1:p[6]??0,p2:p[7]??0};}
    if(cameras.has(id))throw new Error('Duplicate COLMAP camera ID');
    cameras.set(id,{width:Number(w),height:Number(h),fx,fy,cx:cx-.5,cy:cy-.5,distortion});
  }
  const views=[],lines=imagesText.split(/\r?\n/);let observation=false;
  for(const line of lines){
    if(line.trimStart().startsWith('#'))continue;
    if(observation){observation=false;continue;}
    if(!line.trim())continue;
    const parts=line.trim().split(/\s+/);
    if(parts.length<10)throw new Error('Invalid COLMAP image record');
    const c=cameras.get(parts[8]);if(!c)throw new Error('COLMAP image refers to an unknown camera');
    views.push({...c,id:parts[0],R:quaternionMatrix(parts.slice(1,5).map(Number)),t:parts.slice(5,8).map(Number),image:parts.slice(9).join(' ')});
    observation=true;
  }
  return views.sort((a,b)=>a.image.localeCompare(b.image,undefined,{numeric:true}));
}

/** Points from an ASCII or binary little-endian PLY with float x, y, z vertex properties. */
export function parsePlyPoints(bytes) {
  const b = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const headerEnd = (() => { for (let i = 0; i < Math.min(b.length, 65536) - 10; i++) if (b[i] === 101 && String.fromCharCode(...b.subarray(i, i + 10)) === 'end_header') return i + 10; return -1; })();
  if (headerEnd < 0) throw new Error('PLY header has no end_header');
  const header = String.fromCharCode(...b.subarray(0, headerEnd)).split(/\r?\n/);
  const format = header.find(l => l.startsWith('format'))?.split(/\s+/)[1];
  let count = 0, inVertex = false; const props = [];
  for (const l of header) {
    const p = l.trim().split(/\s+/);
    if (p[0] === 'element') { inVertex = p[1] === 'vertex'; if (inVertex) count = Number(p[2]); }
    else if (p[0] === 'property' && inVertex) props.push({ type: p[1], name: p[2] });
  }
  const ix = ['x', 'y', 'z'].map(n => props.findIndex(p => p.name === n));
  if (ix.some(i => i < 0) || !Number.isInteger(count)) throw new Error('PLY needs x, y, z vertex properties');
  let o = headerEnd; while (b[o] === 13 || b[o] === 10) o++;
  const out = new Float64Array(count * 3);
  if (format === 'ascii') {
    const lines = new TextDecoder().decode(b.subarray(o)).split(/\r?\n/);
    for (let i = 0; i < count; i++) { const v = lines[i].trim().split(/\s+/).map(Number); for (let a = 0; a < 3; a++) out[i*3+a] = v[ix[a]]; }
  } else if (format === 'binary_little_endian') {
    const size = { char: 1, uchar: 1, int8: 1, uint8: 1, short: 2, ushort: 2, int16: 2, uint16: 2, int: 4, uint: 4, int32: 4, uint32: 4, float: 4, float32: 4, double: 8, float64: 8 };
    const offs = []; let stride = 0; for (const p of props) { offs.push(stride); stride += size[p.type] ?? NaN; }
    if (!Number.isFinite(stride)) throw new Error('Unsupported PLY property type');
    const dv = new DataView(b.buffer, b.byteOffset + o);
    for (let i = 0; i < count; i++) for (let a = 0; a < 3; a++) {
      const p = props[ix[a]], at = i*stride + offs[ix[a]];
      out[i*3+a] = p.type.startsWith('double') || p.type === 'float64' ? dv.getFloat64(at, true) : dv.getFloat32(at, true);
    }
  } else throw new Error(`Unsupported PLY format ${format}`);
  return out;
}

/** Per-view search bounds from scene points: the lo..hi quantiles of the depths of
 * points that project inside the image, widened by `margin`. Views that see fewer
 * than `minPoints` points keep no bounds. */
export function depthRangesFromPoints(views, points, { lo = 0.01, hi = 0.99, margin = 0.15, minPoints = 50 } = {}) {
  for (const v of views) {
    const ds = [];
    for (let i = 0; i < points.length; i += 3) {
      const X = [points[i], points[i+1], points[i+2]];
      const z = v.R[6]*X[0] + v.R[7]*X[1] + v.R[8]*X[2] + v.t[2];
      if (!(z > 1e-6)) continue;
      const x = v.fx*(v.R[0]*X[0] + v.R[1]*X[1] + v.R[2]*X[2] + v.t[0])/z + v.cx, y = v.fy*(v.R[3]*X[0] + v.R[4]*X[1] + v.R[5]*X[2] + v.t[1])/z + v.cy;
      if (x >= 0 && y >= 0 && x <= v.width-1 && y <= v.height-1) ds.push(z);
    }
    if (ds.length < minPoints) continue;
    ds.sort((a, b) => a - b);
    const q = p => ds[Math.round(p * (ds.length - 1))];
    v.depthRange = { near: q(lo) * (1 - margin), far: q(hi) * (1 + margin), points: ds.length };
  }
  return views;
}

export async function importCalibration({transforms,colmap,images,points,maxViews=24,maxSide=192,holdoutEvery=8,onProgress}) {
  if(!Number.isInteger(maxViews)||maxViews<4||maxViews>512)throw new Error('max-views must be in 4..512');
  let cameras,root,provenance,pointsFile=null;
  if(transforms){
    const bytes=await readFile(transforms);
    const meta=JSON.parse(bytes);cameras=nerfstudioCameras(meta);root=dirname(resolve(transforms));pointsFile=typeof meta.ply_file_path==='string'?meta.ply_file_path:null;
    provenance={format:'nerfstudio-transforms',calibrationSha256:hash(bytes),dataset:meta.ares_source??null,pixelConvention:'Principal points converted from image-corner to integer-centre coordinates'};
  }else{
    const c=await readFile(join(colmap,'cameras.txt'),'utf8'),i=await readFile(join(colmap,'images.txt'),'utf8');
    cameras=colmapCameras(c,i);root=resolve(images??join(colmap,'images'));
    provenance={format:'colmap-text',calibrationSha256:hash(c+'\n'+i)};
  }
  const count=Math.min(maxViews,cameras.length);
  const selected=Array.from({length:count},(_,i)=>cameras[Math.floor(i*cameras.length/count)]);
  const split=splitViews(selected,holdoutEvery),views=[];
  for(let i=0;i<split.length;i++){
    const c=split[i];onProgress?.({stage:'image',index:i,total:split.length,id:c.id});
    if(![c.width,c.height,c.fx,c.fy,c.cx,c.cy].every(Number.isFinite)||c.fx<=0||c.fy<=0)throw new Error(`${c.id}: invalid calibration intrinsics`);
    const path=transforms&&images?join(resolve(images),basename(c.image)):resolve(root,c.image);
    const image=await decodeImage(path),sx=image.width/c.width,sy=image.height/c.height;
    // Resized capture pyramids retain the original calibration in transforms.json.
    const input={...c,...image,fx:c.fx*sx,fy:c.fy*sy,cx:(c.cx+.5)*sx-.5,cy:(c.cy+.5)*sy-.5};
    const resized=resizeView(input,maxSide),view=undistort(resized,c.distortion);
    delete view.distortion;views.push(view);
  }
  validateViews(views);
  // Scene points give each camera its own depth search interval.
  const pointsPath=points??(transforms&&pointsFile?resolve(root,pointsFile):null);
  if(pointsPath){
    let bytes=null;
    try{bytes=await readFile(pointsPath);}catch(error){if(points)throw error;}
    if(bytes){depthRangesFromPoints(views,parsePlyPoints(bytes));provenance.depthRanges={source:basename(pointsPath),rule:'1st to 99th percentile of visible point depths, widened by 15%'};}
  }
  return {views,source:{...provenance,registeredViews:cameras.length,selectedViews:views.length,
    splitPolicy:`Every ${holdoutEvery}th selected image is reserved for surface evaluation`,
    calibrationScope:'Supplied poses may have been estimated jointly using all source images'}};
}
