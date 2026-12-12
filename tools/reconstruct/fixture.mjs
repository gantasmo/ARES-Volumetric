import { unproject } from './surface.mjs';

/** Deterministic curved Lambertian surface. Truth is returned separately and is
 * never passed to the reconstruction function. Not a representative scene corpus.
 */
export function syntheticCapture(width = 96, height = 72) {
  const surfaceZ = (x,y) => 2 + 0.18*x + 0.08*Math.sin(3*x)*Math.cos(2*y);
  function camera(id, split, centre, yaw) {
    const c = Math.cos(yaw), s = Math.sin(yaw), R = [c,0,s,0,1,0,-s,0,c];
    const t = [0,1,2].map(i => -R.slice(i*3,i*3+3).reduce((a,v,j)=>a+v*centre[j],0));
    return { id, split, width, height, fx: width*0.94, fy: width*0.94, cx: (width-1)/2, cy: (height-1)/2, R, t };
  }
  const cameras = [camera('reference','train',[0,0,0],0), camera('left','train',[-0.18,0,0],0.04), camera('right','train',[0.18,0.015,0],-0.04), camera('held-out','test',[0.07,0.06,0],-0.02)];
  const truth = new Map();
  const views = cameras.map(v => {
    const rgb = new Uint8Array(width*height*3), depth = new Float32Array(width*height);
    const origin = unproject(v,v.cx,v.cy,0);
    for (let y=0; y<height; y++) for (let x=0; x<width; x++) {
      const at1 = unproject(v,x,y,1), ray = at1.map((p,i)=>p-origin[i]);
      let lo = 0.5, hi = 4;
      for (let k=0; k<30; k++) {
        const mid = (lo+hi)/2, p = origin.map((v,i)=>v+mid*ray[i]);
        if (p[2] < surfaceZ(p[0],p[1])) lo=mid; else hi=mid;
      }
      const z = (lo+hi)/2, p = origin.map((v,i)=>v+z*ray[i]), i = y*width+x;
      depth[i] = z;
      const colors = [0.5+0.22*Math.sin(17*p[0]+4*p[1])+0.2*Math.cos(13*p[1]-p[0]), 0.5+0.24*Math.sin(11*p[0]-19*p[1])+0.17*Math.cos(23*p[0]+3*p[1]), 0.5+0.25*Math.cos(21*p[0]+11*p[1])+0.15*Math.sin(9*p[1])];
      for (let c=0;c<3;c++) rgb[i*3+c]=Math.round(Math.max(0,Math.min(1,colors[c]))*255);
    }
    truth.set(v.id,depth);
    return { ...v, rgb };
  });
  return { views, truth };
}

/** Foreground board over a textured background for evaluation across occlusion boundaries. */
export function occlusionCapture(width=96,height=72){
  const truth=new Map(),views=[];
  const centres=[-.3,-.15,0,.15,.3,.06];
  for(let c=0;c<centres.length;c++){
    const v={id:`view-${c}`,split:c===5?'test':'train',width,height,fx:width*.9,fy:width*.9,cx:(width-1)/2,cy:(height-1)/2,R:[1,0,0,0,1,0,0,0,1],t:[-centres[c],0,0]};
    const rgb=new Uint8Array(width*height*3),depth=new Float32Array(width*height);
    for(let y=0;y<height;y++)for(let x=0;x<width;x++){
      const front=unproject(v,x,y,1.65),hit=front[0]>-.23&&front[0]<.18&&front[1]>-.35&&front[1]<.35;
      const z=hit?1.65:2.45,p=unproject(v,x,y,z),i=y*width+x;
      depth[i]=z;
      const colors=[.5+.23*Math.sin(19*p[0]+5*p[1])+.18*Math.cos(17*p[1]),.5+.25*Math.cos(23*p[0]-13*p[1]),.5+.24*Math.sin(11*p[0]+29*p[1])];
      for(let k=0;k<3;k++)rgb[i*3+k]=Math.round((hit?colors[(k+1)%3]:colors[k])*255);
    }
    views.push({...v,rgb});truth.set(v.id,depth);
  }
  return {views,truth};
}
