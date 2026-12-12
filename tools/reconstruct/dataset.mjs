import { readFile, writeFile } from 'node:fs/promises';
import { resolve, dirname, join, extname } from 'node:path';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { createHash } from 'node:crypto';
import { ffmpegPath } from '@ares/encoder';
import { sample, validateViews } from './surface.mjs';

const exec = promisify(execFile);
export const hash = bytes => createHash('sha256').update(bytes).digest('hex');

/** PPM provides the actual decoded dimensions, avoiding ambiguous raw byte counts. */
export function parsePpm(bytes) {
  const b = Buffer.from(bytes); let offset = 0;
  const token = () => {
    for (;;) {
      while (offset < b.length && b[offset] <= 32) offset++;
      if (b[offset] !== 35) break;
      while (offset < b.length && b[offset] !== 10) offset++;
    }
    const start = offset;
    while (offset < b.length && b[offset] > 32) offset++;
    return b.toString('ascii', start, offset);
  };
  if (token() !== 'P6') throw new Error('Expected a binary RGB PPM image');
  const width = Number(token()), height = Number(token()), max = Number(token());
  if (max !== 255 || ![width,height].every(n=>Number.isInteger(n)&&n>=8&&n<=4096)) throw new Error('Unsupported PPM dimensions or range');
  if (b[offset] === 13 && b[offset+1] === 10) offset += 2;
  else if (offset < b.length && b[offset] <= 32) offset++;
  else throw new Error('Missing PPM separator');
  if (b.length-offset !== width*height*3) throw new Error('Incorrect PPM pixel length');
  return {width,height,rgb:new Uint8Array(b.subarray(offset))};
}

export async function decodeImage(path) {
  const r = await exec(ffmpegPath(), ['-v','error','-noautorotate','-i',path,'-frames:v','1','-f','image2pipe','-vcodec','ppm','pipe:1'],
    {encoding:'buffer',maxBuffer:4096*4096*3+4096,windowsHide:true});
  return parsePpm(r.stdout);
}

export function resizeView(view, maxSide) {
  if (!Number.isInteger(maxSide) || maxSide < 8 || maxSide > 4096) throw new Error('max-side must be an integer in 8..4096');
  const scale=Math.min(1,maxSide/Math.max(view.width,view.height));
  if (scale===1) return view;
  const width=Math.max(8,Math.round(view.width*scale)),height=Math.max(8,Math.round(view.height*scale));
  const sx=width/view.width,sy=height/view.height,rgb=new Uint8Array(width*height*3),mask=new Uint8Array(width*height);
  for(let y=0;y<height;y++) for(let x=0;x<width;x++) {
    const c=sample(view,Math.max(0,Math.min(view.width-1,(x+.5)/sx-.5)),Math.max(0,Math.min(view.height-1,(y+.5)/sy-.5)));
    if(c){mask[y*width+x]=1;for(let k=0;k<3;k++)rgb[(y*width+x)*3+k]=Math.round(c[k]*255);}
  }
  return {...view,width,height,rgb,mask,fx:view.fx*sx,fy:view.fy*sy,cx:(view.cx+.5)*sx-.5,cy:(view.cy+.5)*sy-.5};
}

/** Forward Brown-Conrady distortion maps each ideal output ray to the source image. */
export function undistort(view, distortion={}) {
  const {k1=0,k2=0,k3=0,k4=0,p1=0,p2=0,model='OPENCV'}=distortion;
  if (![k1,k2,k3,k4,p1,p2].every(Number.isFinite) || !['OPENCV','OPENCV_FISHEYE'].includes(model) || (model==='OPENCV'&&k4!==0)) throw new Error('Unsupported distortion coefficients');
  const rgb=new Uint8Array(view.rgb.length),mask=new Uint8Array(view.width*view.height);
  for(let y=0;y<view.height;y++)for(let x=0;x<view.width;x++){
    const nx=(x-view.cx)/view.fx,ny=(y-view.cy)/view.fy,r2=nx*nx+ny*ny;
    let dx,dy;
    if(model==='OPENCV_FISHEYE'){
      const r=Math.sqrt(r2),theta=Math.atan(r),t2=theta*theta;
      const distorted=theta*(1+k1*t2+k2*t2**2+k3*t2**3+k4*t2**4),scale=r>1e-10?distorted/r:1;
      dx=nx*scale;dy=ny*scale;
    }else{
      const radial=1+k1*r2+k2*r2*r2+k3*r2*r2*r2;
      dx=nx*radial+2*p1*nx*ny+p2*(r2+2*nx*nx);dy=ny*radial+p1*(r2+2*ny*ny)+2*p2*nx*ny;
    }
    const c=sample(view,view.fx*dx+view.cx,view.fy*dy+view.cy),i=y*view.width+x;
    if(c){mask[i]=1;for(let k=0;k<3;k++)rgb[i*3+k]=Math.round(c[k]*255);}
  }
  return {...view,rgb,mask};
}

export function splitViews(views, holdoutEvery=8) {
  if(!Number.isInteger(holdoutEvery)||holdoutEvery<2)throw new Error('holdout-every must be at least 2');
  if(views.length<4)throw new Error('A capture requires at least four registered views for training and evaluation');
  const result=views.map((v,i)=>({...v,split:i%holdoutEvery===Math.min(holdoutEvery-1,views.length-1)?'test':'train'}));
  if(result.filter(v=>v.split==='train').length<3)throw new Error('The split requires at least three training images');
  return result;
}

export async function loadDataset(path, {maxSide}={}) {
  const raw=await readFile(path),manifest=JSON.parse(raw);
  if(manifest.version!==1||manifest.convention!=='opencv-world-to-camera'||!Array.isArray(manifest.views))throw new Error('Expected dataset version 1 and opencv-world-to-camera convention');
  const views=[];
  for(const v of manifest.views){
    if(typeof v.image!=='string')throw new Error('View image path is required');
    const imagePath=resolve(dirname(path),v.image);
    const image=extname(imagePath).toLowerCase()==='.rgb'?{width:v.width,height:v.height,rgb:new Uint8Array(await readFile(imagePath))}:await decodeImage(imagePath);
    if(image.width!==v.width||image.height!==v.height)throw new Error(`${v.id}: image dimensions differ from calibration`);
    const mask=v.maskFile?new Uint8Array(await readFile(resolve(dirname(path),v.maskFile))):undefined;
    const view={...v,...image,mask};
    views.push(maxSide?resizeView(view,maxSide):view);
  }
  validateViews(views);
  return {views,source:{kind:'calibrated-capture',manifestSha256:hash(raw),provenance:manifest.provenance??null}};
}

export async function writeDataset(out,views,provenance={}) {
  validateViews(views);
  const records=[];
  for(let i=0;i<views.length;i++){
    const {rgb,mask,...camera}=views[i],image=`input-${i}.rgb`,maskFile=mask?`input-${i}.mask`:undefined;
    await writeFile(join(out,image),rgb);
    if(mask)await writeFile(join(out,maskFile),mask);
    records.push({...camera,image,maskFile,rgbSha256:hash(rgb)});
  }
  const manifest={version:1,convention:'opencv-world-to-camera',provenance,views:records};
  await writeFile(join(out,'capture.json'),JSON.stringify(manifest,null,2)+'\n');
  return manifest;
}
