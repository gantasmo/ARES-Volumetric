import { writeFile, mkdir } from 'node:fs/promises';
import { resolve, dirname, join } from 'node:path';
import { writeFileSync } from 'node:fs';
import { syntheticCapture, occlusionCapture } from './fixture.mjs';
import { runExperiment, rgbPng } from './experiment.mjs';
import { loadDataset, writeDataset, hash } from './dataset.mjs';
import { importCalibration } from './calibration.mjs';

const args=process.argv.slice(2);
const help=`ARES native reconstruction
  node tools/reconstruct/run.mjs --synthetic --out <new-directory>
  node tools/reconstruct/run.mjs --dataset capture.json --out <new-directory>
  node tools/reconstruct/run.mjs --transforms transforms.json --images images_8 [--points sparse.ply] --out <new-directory>
  node tools/reconstruct/run.mjs --colmap <text-model-directory> --images <images> --out <new-directory>
  Options: --mode multi|single|fused --voxel <auto> --texel <voxel/2> --min-agree 1 --min-component 64
           --max-side 192 --max-views 24 --holdout-every 8
           --references 6 --support 6 --consistency 0.04
           --near 1 --far 4 --planes 96 --step 4 --patch 1 --bits 14 --ratio 1
           --max-cost 0.001 --min-variance 0.00002 --max-depth-jump 0.12
           --reference <training-view-id> --fixture curved|occlusion
           --cost ssd|zncc --uniqueness 1 --subpixel 0|1 --best-k 2 --support-mode nearest|baseline
  Output: scene.ares, report.json, job.json, capture.json, evaluation images
`;
if(args.includes('--help')){console.log(help);process.exit(0);}
let jobPath,job;
function progress(event){
  console.log(`[reconstruct] ${event.stage}${event.id?' '+event.id:''}${event.total?' '+(event.index+1)+'/'+event.total:''}`);
  if(jobPath){job={...job,state:'running',stage:event.stage,progress:event,updatedAt:new Date().toISOString()};writeFileSync(jobPath,JSON.stringify(job,null,2)+'\n');}
}
try{
  const flags=new Map(),numeric=new Set(['near','far','planes','step','patch','bits','ratio','max-side','max-views','holdout-every','references','support','consistency','max-cost','min-variance','max-depth-jump','uniqueness','subpixel','best-k','voxel','min-agree','texel','min-component','coarse-stride']);
  const allowed=['synthetic','dataset','transforms','colmap','images','points','out','reference','mode','fixture','cost','support-mode',...numeric];
  for(let i=0;i<args.length;i++){
    const key=args[i].slice(2);
    if(!args[i].startsWith('--')||!allowed.includes(key)||flags.has(key))throw new Error(`Unknown or duplicate argument: ${args[i]}`);
    if(key==='synthetic')flags.set(key,true);
    else {if(!args[i+1]||args[i+1].startsWith('--'))throw new Error(`Missing value for --${key}`);flags.set(key,args[++i]);}
  }
  if(['synthetic','dataset','transforms','colmap'].filter(k=>flags.has(k)).length!==1||!flags.has('out'))throw new Error(help);
  const map={'max-side':'maxSide','max-views':'maxViews','holdout-every':'holdoutEvery',references:'maxReferences',support:'supportLimit','max-cost':'maxCost','min-variance':'minVariance','max-depth-jump':'maxDepthJump','best-k':'bestK','min-agree':'minAgree','min-component':'minComponent','coarse-stride':'coarseStride'};
  const options=Object.fromEntries([...flags].filter(([k])=>numeric.has(k)).map(([k,v])=>[map[k]??k,Number(v)]));
  if(Object.values(options).some(v=>!Number.isFinite(v)))throw new Error('Numeric settings must be finite');
  options.mode=flags.get('mode')??'multi';options.reference=flags.get('reference');options.onProgress=progress;
  options.cost=flags.get('cost')??'ssd';options.supportMode=flags.get('support-mode')??'nearest';options.subpixel=options.subpixel===1;
  if(!['ssd','zncc'].includes(options.cost))throw new Error('cost must be ssd or zncc');
  if(!['nearest','baseline'].includes(options.supportMode))throw new Error('support-mode must be nearest or baseline');
  if(!['multi','single','fused'].includes(options.mode))throw new Error('mode must be multi, single or fused');
  const out=resolve(flags.get('out'));
  await mkdir(dirname(out),{recursive:true});await mkdir(out);
  jobPath=join(out,'job.json');job={state:'running',startedAt:new Date().toISOString(),arguments:args};
  progress({stage:'input'});
  let views,source;
  if(flags.has('synthetic')){
    const fixture=flags.get('fixture')??'curved';
    if(!['curved','occlusion'].includes(fixture))throw new Error('fixture must be curved or occlusion');
    views=(fixture==='curved'?syntheticCapture:occlusionCapture)().views;source={kind:'synthetic',fixture};
  }else if(flags.has('dataset')){
    ({views,source}=await loadDataset(resolve(flags.get('dataset')),{maxSide:options.maxSide??192}));
    if(source && typeof source==='object' && source.provenance && typeof source.provenance==='object') source=source.provenance;
  }else{
    ({views,source}=await importCalibration({transforms:flags.get('transforms'),colmap:flags.get('colmap'),images:flags.get('images'),points:flags.get('points'),...options}));
  }
  progress({stage:'dataset'});
  await writeDataset(out,views,source);
  progress({stage:'reconstruction'});
  const result=await runExperiment(views,options);
  progress({stage:'output'});
  await writeFile(join(out,'scene.ares'),result.bytes);
  for(let i=0;i<result.renders.length;i++){
    const rendered=result.renders[i];
    await writeFile(join(out,`held-out-${i}.png`),rgbPng(rendered));
    await writeFile(join(out,`target-${i}.png`),rgbPng(views.find(v=>v.id===rendered.id)));
    const coverage={...rendered,rgb:new Uint8Array(rendered.rgb.length)};
    for(let p=0;p<rendered.depth.length;p++)if(Number.isFinite(rendered.depth[p]))coverage.rgb.fill(255,p*3,p*3+3);
    await writeFile(join(out,`coverage-${i}.png`),rgbPng(coverage));
  }
  const report={...result.report,source,node:process.version,platform:process.platform,
    inputHashes:views.map(v=>({id:v.id,rgbSha256:hash(v.rgb),maskSha256:v.mask?hash(v.mask):null}))};
  await writeFile(join(out,'report.json'),JSON.stringify(report,null,2)+'\n');
  writeFileSync(jobPath,JSON.stringify({...job,state:'complete',stage:'complete',finishedAt:new Date().toISOString(),aresBytes:result.bytes.length},null,2)+'\n');
  console.log(JSON.stringify({aresBytes:report.aresBytes,triangles:report.encodedTriangles,heldOut:report.heldOut,timingsMs:report.timingsMs},null,2));
}catch(error){
  if(jobPath)writeFileSync(jobPath,JSON.stringify({...job,state:'failed',error:error.message,finishedAt:new Date().toISOString()},null,2)+'\n');
  console.error(`[reconstruct] ${error.message}`);process.exitCode=1;
}
