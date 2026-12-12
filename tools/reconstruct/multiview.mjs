import { reconstruct, project, unproject, renderSurface, validateViews } from './surface.mjs';

/** 'baseline' ranks candidates by triangulation angle at the middle of the
 * search interval along the reference's optical axis, preferring angles near
 * `targetAngle` degrees and rejecting those under `minAngle`. 'nearest' is the
 * original ranking by distance over squared viewing-direction alignment. */
export function selectSupport(views,ref,limit=6,{mode='nearest',near=1,far=4,minAngle=2,targetAngle=12}={}) {
  const centre=unproject(ref,ref.cx,ref.cy,0);
  if(mode==='baseline'){
    const zMid=2/(1/near+1/far),point=unproject(ref,ref.cx,ref.cy,zMid);
    const ray=c=>{const d=point.map((x,i)=>x-c[i]),n=Math.hypot(...d);return d.map(x=>x/n);};
    const refRay=ray(centre);
    return views.filter(v=>v.split==='train'&&v.id!==ref.id).map(v=>{
      const other=unproject(v,v.cx,v.cy,0),q=project(v,point);
      const r=ray(other),angle=Math.acos(Math.max(-1,Math.min(1,refRay[0]*r[0]+refRay[1]*r[1]+refRay[2]*r[2])))*180/Math.PI;
      const alignment=ref.R[6]*v.R[6]+ref.R[7]*v.R[7]+ref.R[8]*v.R[8];
      const inView=q&&q[0]>=0&&q[1]>=0&&q[0]<=v.width-1&&q[1]<=v.height-1;
      return {v,angle,alignment,inView,score:Math.abs(Math.log(Math.max(angle,1e-3)/targetAngle))};
    }).filter(x=>x.inView&&x.alignment>0.5&&x.angle>=minAngle).sort((a,b)=>a.score-b.score||a.v.id.localeCompare(b.v.id)).slice(0,limit).map(x=>x.v);
  }
  return views.filter(v=>v.split==='train'&&v.id!==ref.id).map(v=>{
    const other=unproject(v,v.cx,v.cy,0),distance=Math.hypot(...centre.map((x,i)=>x-other[i]));
    const alignment=ref.R[6]*v.R[6]+ref.R[7]*v.R[7]+ref.R[8]*v.R[8];
    return {v,distance,alignment,score:distance/(Math.max(0.05,alignment)**2)};
  }).filter(x=>x.distance>1e-6&&x.alignment>0.1).sort((a,b)=>a.score-b.score||a.v.id.localeCompare(b.v.id)).slice(0,limit).map(x=>x.v);
}

export function packAtlases(references) {
  const columns=Math.ceil(Math.sqrt(references.length)),rows=Math.ceil(references.length/columns),border=2;
  const tileW=Math.max(...references.map(v=>v.width))+border*2,tileH=Math.max(...references.map(v=>v.height))+border*2;
  const width=columns*tileW,height=rows*tileH;
  if(width>4096||height>4096)throw new Error('Atlas exceeds 4096 pixels; reduce max-side or reference count');
  const rgb=new Uint8Array(width*height*3),tiles=[];
  for(let i=0;i<references.length;i++){
    const v=references[i],ox=(i%columns)*tileW+border,oy=Math.floor(i/columns)*tileH+border;
    tiles.push({x:ox,y:oy,width:v.width,height:v.height});
    for(let y=-border;y<v.height+border;y++)for(let x=-border;x<v.width+border;x++){
      const sx=Math.max(0,Math.min(v.width-1,x)),sy=Math.max(0,Math.min(v.height-1,y));
      rgb.set(v.rgb.subarray((sy*v.width+sx)*3,(sy*v.width+sx)*3+3),((oy+y)*width+ox+x)*3);
    }
  }
  return {atlas:{width,height,rgb},tiles};
}

function depthAt(seed,p){
  const q=project(seed.reference,p);
  if(!q)return null;
  const step=seed.xs[1]-seed.xs[0],x=Math.round((q[0]-seed.xs[0])/step),y=Math.round((q[1]-seed.ys[0])/step);
  if(x<0||y<0||x>=seed.xs.length||y>=seed.ys.length)return null;
  const depth=seed.depths[y*seed.xs.length+x];
  return depth>0?{depth,predicted:q[2]}:null;
}

/** Multiple observed surface patches in one atlas. Overlap is removed where an
 * existing patch covers a candidate triangle. Cross-view disagreement is rejected.
 * Boundaries remain independent; watertight remeshing is a later operation.
 */
export function reconstructMultiple(views,options={}) {
  validateViews(views);
  const {maxReferences=6,supportLimit=6,consistency=0.04}=options;
  if(!Number.isInteger(maxReferences)||maxReferences<1||maxReferences>32||!Number.isInteger(supportLimit)||supportLimit<2||supportLimit>32||!Number.isFinite(consistency)||consistency<=0||consistency>0.5)throw new Error('Invalid multiview settings');
  const train=views.filter(v=>v.split==='train'),count=Math.min(train.length,maxReferences);
  let refs=Array.from({length:count},(_,i)=>train[Math.floor(i*train.length/count)]);
  if(options.reference){
    const requested=train.find(v=>v.id===options.reference);
    if(!requested)throw new Error('Reference must be a training view');
    refs=[requested,...refs.filter(v=>v!==requested)].slice(0,count);
  }
  const seeds=[],skipped=[];
  for(let i=0;i<refs.length;i++){
    const ref=refs[i],support=selectSupport(train,ref,supportLimit,{mode:options.supportMode??'nearest',
      near:options.near??ref.depthRange?.near??1,far:options.far??ref.depthRange?.far??4});
    options.onProgress?.({stage:'reference',index:i,total:refs.length,id:ref.id});
    if(support.length<2){skipped.push({id:ref.id,reason:'Insufficient overlapping support cameras'});continue;}
    try{
      const seed=reconstruct([ref,...support],{...options,reference:ref.id,bestSupport:true,
        near:options.near??ref.depthRange?.near,far:options.far??ref.depthRange?.far});
      seeds.push(seed);
    }catch(error){
      if(!error.message.startsWith('No supported surface triangles'))throw error;
      skipped.push({id:ref.id,reason:error.message});
    }
  }
  if(!seeds.length)throw new Error('No reconstructable reference views; inspect calibration, depth bounds and matching cost');
  const {atlas,tiles}=packAtlases(seeds.map(s=>s.reference));
  const positions=[],uvs=[],indices=[];
  let overlapRejected=0,inconsistentRejected=0;
  const frame=()=>({positions:Float32Array.from(positions),uvs:Float32Array.from(uvs),indices:Uint32Array.from(indices)});
  const dummy={width:1,height:1,rgb:new Uint8Array(3)};
  const patchStats=[];
  for(let s=0;s<seeds.length;s++){
    const seed=seeds[s],f=seed.frame,ref=seed.reference,tile=tiles[s];
    const prior=indices.length?renderSurface(frame(),dummy,ref):null;
    const remap=new Map();let kept=0;
    for(let t=0;t<f.indices.length;t+=3){
      const ids=Array.from(f.indices.subarray(t,t+3));
      const world=ids.map(i=>[f.positions[i*3],-f.positions[i*3+1],-f.positions[i*3+2]]);
      const centre=[0,1,2].map(a=>(world[0][a]+world[1][a]+world[2][a])/3);
      const samples=[...world,centre];
      let agree=0,frontConflict=0;
      for(const other of seeds){
        if(other===seed)continue;
        const d=depthAt(other,centre);
        if(!d)continue;
        if(Math.abs(d.depth-d.predicted)<=consistency*d.depth)agree++;
        else if(d.predicted<d.depth*(1-consistency))frontConflict++;
      }
      if(frontConflict>0&&agree===0){inconsistentRejected++;continue;}
      const covered=prior&&samples.every(p=>{
        const q=project(ref,p);if(!q)return false;
        const x=Math.round(q[0]),y=Math.round(q[1]);
        if(x<0||y<0||x>=ref.width||y>=ref.height)return false;
        const z=prior.depth[y*ref.width+x];
        return Number.isFinite(z)&&Math.abs(z-q[2])<=consistency*q[2];
      });
      if(covered){overlapRejected++;continue;}
      for(const id of ids){
        if(!remap.has(id)){
          remap.set(id,positions.length/3);positions.push(...f.positions.subarray(id*3,id*3+3));
          uvs.push((tile.x+f.uvs[id*2]*ref.width)/atlas.width,(tile.y+f.uvs[id*2+1]*ref.height)/atlas.height);
        }
        indices.push(remap.get(id));
      }
      kept++;
    }
    patchStats.push({id:ref.id,triangles:kept,accepted:seed.stats.accepted,supportViews:seed.stats.supportViews});
  }
  if(!indices.length)throw new Error('Cross-view filtering rejected all triangles');
  return {frame:frame(),atlas,reference:seeds[0].reference,
    stats:{attempted:seeds.reduce((n,s)=>n+s.stats.attempted,0),accepted:seeds.reduce((n,s)=>n+s.stats.accepted,0),
      vertices:positions.length/3,triangles:indices.length/3,trainingViews:train.map(v=>v.id),referenceViews:seeds.map(s=>s.reference.id),
      patchStats,skipped,overlapRejected,inconsistentRejected}};
}
