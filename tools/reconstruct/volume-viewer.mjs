import {Demuxer,decodeVolumeBlock,meshoptReady,VolumeRenderer,orbitMatrices,multiply} from '@ares/core';

const cfg=window.__ARES_VOLUME__,canvas=document.querySelector('canvas'),status=document.querySelector('#status');
const gl=canvas.getContext('webgl2',{alpha:false,antialias:false,preserveDrawingBuffer:true,powerPreference:'high-performance'});
if(!gl)throw new Error('WebGL2 is required for volume inspection');
await meshoptReady();
const bytes=Uint8Array.from(atob(cfg.bytes),c=>c.charCodeAt(0));
const file=Demuxer.parse(bytes),chunk=Demuxer.chunkAt(file,file.gopIndex[0]);
const volume=decodeVolumeBlock(Demuxer.geometryBlocks(file,chunk)[0].data),box=chunk.gopAabb;
const renderer=new VolumeRenderer(gl);renderer.upload(volume);
const centre=box.min.map((v,i)=>(v+box.max[i])/2),diagonal=Math.hypot(...box.max.map((v,i)=>v-box.min[i]));
let orbit={target:centre,azimuth:.5,elevation:.2,distance:diagonal*.8},selected=0,steps=384;
const select=document.querySelector('#camera');
cfg.views.forEach((v,i)=>{const option=document.createElement('option');option.value=i;option.textContent=`Camera ${v.id} · ${v.split}`;select.append(option);});

function calibrated(v){
  const flip=[1,-1,-1],view=new Float32Array(16);view[15]=1;
  for(let r=0;r<3;r++){for(let c=0;c<3;c++)view[c*4+r]=flip[r]*v.R[r*3+c]*flip[c];view[12+r]=flip[r]*v.t[r];}
  const p=new Float32Array(16),near=.01,far=10000;
  p[0]=2*v.fx/v.width;p[5]=2*v.fy/v.height;p[8]=1-2*(v.cx+.5)/v.width;p[9]=2*(v.cy+.5)/v.height-1;
  p[10]=far/(near-far);p[14]=near*far/(near-far);p[11]=-1;
  return multiply(p,view);
}
function enterOrbit(v){
  const flip=[1,-1,-1],eye=[0,1,2].map(c=>-flip[c]*(v.R[c]*v.t[0]+v.R[3+c]*v.t[1]+v.R[6+c]*v.t[2]));
  const forward=[v.R[6],-v.R[7],-v.R[8]],distance=Math.max(diagonal*.15,Math.hypot(...centre.map((c,i)=>c-eye[i])));
  orbit={target:eye.map((c,i)=>c+forward[i]*distance),distance,azimuth:Math.atan2(-forward[0],-forward[2]),elevation:Math.asin(Math.max(-.99,Math.min(.99,-forward[1])))};
}
function draw(){
  const v=selected>=0?cfg.views[selected]:null;
  const width=v?v.width*3:Math.min(1200,Math.round(canvas.clientWidth*devicePixelRatio));
  const height=v?v.height*3:Math.min(900,Math.round(canvas.clientHeight*devicePixelRatio));
  if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height;}
  renderer.render(v?calibrated(v):orbitMatrices(orbit,width/height).viewProj,box,steps);
  status.textContent=`${v?'Capture camera '+v.id:'Free 3D orbit'} · ${volume.dimensions.join(' × ')} voxels · ${(bytes.length/1e6).toFixed(2)} MB ARES`;
}
select.onchange=()=>{selected=Number(select.value);enterOrbit(cfg.views[selected]);draw();};
document.querySelector('#orbit').onclick=()=>{if(selected>=0)enterOrbit(cfg.views[selected]);selected=-1;draw();};
document.querySelector('#frame').onclick=()=>{selected=-1;orbit={target:centre,azimuth:.5,elevation:.2,distance:diagonal*.8};draw();};
document.querySelector('#samples').oninput=e=>{steps=Number(e.target.value);draw();};
let last=null;
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);last=[e.clientX,e.clientY];if(selected>=0){enterOrbit(cfg.views[selected]);selected=-1;}};
canvas.onpointermove=e=>{if(!last)return;const dx=e.clientX-last[0],dy=e.clientY-last[1];last=[e.clientX,e.clientY];
  if(e.shiftKey||e.buttons===2){const scale=orbit.distance*.002;orbit.target[0]-=dx*scale*Math.cos(orbit.azimuth);orbit.target[2]+=dx*scale*Math.sin(orbit.azimuth);orbit.target[1]+=dy*scale;}
  else{orbit.azimuth-=dx*.005;orbit.elevation=Math.max(-1.5,Math.min(1.5,orbit.elevation+dy*.005));}draw();};
canvas.onpointerup=()=>last=null;canvas.onpointercancel=()=>last=null;canvas.oncontextmenu=e=>e.preventDefault();
canvas.addEventListener('wheel',e=>{e.preventDefault();if(selected>=0){enterOrbit(cfg.views[selected]);selected=-1;}orbit.distance=Math.max(.02,orbit.distance*Math.exp(e.deltaY*.001));draw();},{passive:false});
window.addEventListener('resize',draw);enterOrbit(cfg.views[0]);draw();
// Deterministic hooks for headless validation of calibrated and novel 3D viewpoints.
window.volumeInspection={file,volume,box,draw,capture:(index,width,height)=>{selected=index;canvas.width=width??cfg.views[index].width;canvas.height=height??cfg.views[index].height;renderer.render(calibrated(cfg.views[index]),box,steps);return canvas.toDataURL();},orbit:(azimuth,elevation)=>{selected=-1;orbit={target:centre,distance:diagonal*.8,azimuth,elevation};draw();return canvas.toDataURL();},ready:true};
