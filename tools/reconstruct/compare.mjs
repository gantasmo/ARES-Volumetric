import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {resolve,join,dirname,relative} from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {performance} from 'node:perf_hooks';
import {Demuxer,decodeGeometryBlock,meshoptReady} from '@ares/core';
import {decodedMeshToFrame,writeSpz,parseSpz,writeSplatFile,parseSplatFile,writeSplatPly,parsePlySplat} from '@ares/encoder';
import {loadDataset,writeDataset,hash} from './dataset.mjs';
import {readOwnAtlas,rgbPng} from './experiment.mjs';
import {renderSurface} from './surface.mjs';
import {runTool} from './capture.mjs';

const here=dirname(fileURLToPath(import.meta.url));
const attributes={positions:3,rotations:4,scales:3,opacities:1,colors:3};
export async function readModel(path){
  const m=JSON.parse(await readFile(path,'utf8'));
  if(m.version!==1||m.coordinates!=='capture-world'||!Number.isInteger(m.count)||m.count<1||![0,1,2,3].includes(m.shDegree))throw new Error('Invalid model manifest');
  const frame={count:m.count,shDegree:m.shDegree};
  for(const [key,stride] of Object.entries({...attributes,sh:((m.shDegree+1)**2-1)*3})){
    const bytes=await readFile(resolve(dirname(path),m.files[key]));
    if(bytes.length!==m.count*stride*4)throw new Error('Invalid model attribute length: '+key);
    const a=new Float32Array(m.count*stride),dv=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
    for(let i=0;i<a.length;i++){a[i]=dv.getFloat32(i*4,true);if(!Number.isFinite(a[i]))throw new Error('Non-finite model attribute');}
    frame[key]=a;
  }
  return frame;
}

export async function writeModel(directory,frame){
  await mkdir(directory,{recursive:true});const files={};
  for(const key of [...Object.keys(attributes),'sh']){
    const array=frame[key]??new Float32Array();files[key]=key+'.f32';
    const bytes=Buffer.alloc(array.length*4);for(let i=0;i<array.length;i++)bytes.writeFloatLE(array[i],i*4);
    await writeFile(join(directory,files[key]),bytes);
  }
  const path=join(directory,'model.json');
  await writeFile(path,JSON.stringify({version:1,count:frame.count,shDegree:frame.shDegree,coordinates:'capture-world',files},null,2));
  return path;
}

export function validateInput(report,views){
  if(!report.inputHashes||report.sourceImages.length!==views.length)throw new Error('ARES report must include input hashes');
  for(let i=0;i<views.length;i++){
    const v=views[i],record=report.sourceImages[i],h=report.inputHashes.find(x=>x.id===v.id);
    if(record.id!==v.id||record.split!==v.split||record.width!==v.width||record.height!==v.height||h?.rgbSha256!==hash(v.rgb)||(h.maskSha256??null)!==(v.mask?hash(v.mask):null))throw new Error('Capture differs from ARES source: '+v.id);
  }
  if(views.filter(v=>v.split==='test').length===0)throw new Error('Comparison requires held-out cameras');
}

const escape=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
export function comparisonHtml(report){
  const methods=report.methods;
  const summary=methods.map(m=>`<tr><td>${escape(m.name)}</td><td>${(m.bytes/1000).toFixed(1)}</td><td>${m.pooledPsnrDb?.toFixed(2)??'perfect'}</td><td>${m.meanSsim?.toFixed(3)??'—'}</td><td>${m.count??'—'}</td></tr>`).join('');
  const options=methods.map((m,i)=>`<option value="${i}">${escape(m.name)}</option>`).join('');
  const views=methods[0].views.map((v,i)=>`<option value="${i}">Camera ${escape(v.id)}</option>`).join('');
  const data=JSON.stringify(methods.map(m=>({name:m.name,renders:m.relativeRenders}))).replace(/</g,'\\u003c');
  return `<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>ARES reconstruction comparison</title>
<style>body{font:16px system-ui;background:#111923;color:#edf2f6;max-width:1200px;margin:40px auto;padding:0 24px}h1{font-size:28px}table{border-collapse:collapse;width:100%;margin:24px 0}td,th{text-align:left;border-bottom:1px solid #354350;padding:12px}select{padding:10px;background:#253443;color:inherit;border:1px solid #516478;margin:8px}section{display:grid;grid-template-columns:repeat(3,1fr);gap:20px}figure{margin:0}img{width:100%;max-height:65vh;object-fit:contain;background:#000;image-rendering:auto}figcaption{padding:12px 0}p{color:#b7c5d1}a{color:#8cceff}</style>
<h1>ARES reconstruction comparison</h1><p>Identical rectified capture and reserved cameras. PSNR includes every valid target pixel. SSIM uses fully valid 11-pixel windows. File sizes include the delivered appearance data.</p>
<table><thead><tr><th>Representation</th><th>KB</th><th>PSNR, dB</th><th>SSIM</th><th>Primitives</th></tr></thead><tbody>${summary}</tbody></table>
<label>Camera<select id="view">${views}</select></label><label>Left<select id="left">${options}</select></label><label>Right<select id="right">${options}</select></label>
<section><figure><img id="target"><figcaption>Observation</figcaption></figure><figure><img id="a"><figcaption id="an"></figcaption></figure><figure><img id="b"><figcaption id="bn"></figcaption></figure></section>
<p>ARES geometry coverage and Gaussian alpha are different measures. Full-image PSNR is the common quality comparison. ARES CPU timing and gsplat CUDA timing describe their respective implementations.</p><a href="comparison.json">Measured results</a>
<script>const {view,left,right,target,a,b,an,bn}=Object.fromEntries(['view','left','right','target','a','b','an','bn'].map(id=>[id,document.getElementById(id)]));const methods=${data};right.value=Math.max(0,methods.findLastIndex(m=>m.name.endsWith('/ SPZ')));function update(){const i=view.value;target.src='targets/view-'+i+'.png';for(const [select,img,label] of [[left,a,an],[right,b,bn]]){const m=methods[select.value];img.src=m.renders+'/view-'+i+'.png';label.textContent=m.name;}}for(const s of [view,left,right])s.onchange=update;update();</script>`;
}

export async function compareMain(args){
  if(args.includes('--help')){console.log('node tools/reconstruct/compare.mjs --ares <result-directory> --out <new-directory> [--steps 7000] [--init-count 16000] [--seed 42] [--python <executable>] [--trained <existing-training-directory>]');return;}
  const flags=new Map();
  for(let i=0;i<args.length;i+=2){const k=args[i].slice(2);if(!args[i].startsWith('--')||!['ares','out','steps','init-count','seed','python','trained'].includes(k)||flags.has(k)||!args[i+1])throw new Error('Invalid argument '+args[i]);flags.set(k,args[i+1]);}
  if(!flags.has('ares')||!flags.has('out'))throw new Error('--ares and --out are required');
  const ares=resolve(flags.get('ares')),out=resolve(flags.get('out'));
  const python=flags.get('python')??join(here,'output','gsplat-env',process.platform==='win32'?'Scripts/python.exe':'bin/python');
  const steps=Number(flags.get('steps')??7000),count=Number(flags.get('init-count')??16000),seed=Number(flags.get('seed')??42);
  if(![steps,count,seed].every(Number.isInteger)||steps<1||count<1)throw new Error('Invalid training settings');
  const original=JSON.parse(await readFile(join(ares,'report.json'),'utf8'));
  const {views,source}=await loadDataset(join(ares,'capture.json'),{maxSide:4096});validateInput(original,views);
  await runTool(python,['-c','import torch,gsplat; assert torch.cuda.is_available(), "CUDA unavailable"']);
  await mkdir(dirname(out),{recursive:true});await mkdir(out);
  const status=async(stage,extra={})=>{console.log('[compare] '+stage);await writeFile(join(out,'job.json'),JSON.stringify({state:'running',stage,updatedAt:new Date().toISOString(),...extra},null,2));};
  try{
    await status('prepare');await mkdir(join(out,'capture'));await writeDataset(join(out,'capture'),views,source);
    const dataset=join(out,'capture','capture.json'),captureHash=hash(await readFile(dataset));
    const bytes=await readFile(join(ares,'scene.ares'));await meshoptReady();
    const file=Demuxer.parse(bytes),chunk=Demuxer.chunkAt(file,file.gopIndex[0]);
    const geometry=decodeGeometryBlock(Demuxer.geometryBlocks(file,chunk)[0].data);
    const frame=decodedMeshToFrame(geometry,chunk.gopAabb,file.superblock.quantBitsPos,file.superblock.normalEncoding);
    const atlas=readOwnAtlas(Demuxer.textureAtlas(file).bytes);
    await mkdir(join(out,'ares'));await mkdir(join(out,'targets'));
    const renderTimes=[];
    for(const [i,v] of views.filter(v=>v.split==='test').entries()){
      const start=performance.now(),r=renderSurface(frame,atlas,v);renderTimes.push(performance.now()-start);
      await writeFile(join(out,'ares',`view-${i}.png`),rgbPng(r));await writeFile(join(out,'targets',`view-${i}.png`),rgbPng(v));
      const mask={...r,rgb:new Uint8Array(r.rgb.length)};for(let p=0;p<r.depth.length;p++)if(Number.isFinite(r.depth[p]))mask.rgb.fill(255,p*3,p*3+3);
      await writeFile(join(out,'ares',`coverage-${i}.png`),rgbPng(mask));
    }
    const trainingDir=flags.has('trained')?resolve(flags.get('trained')):join(out,'gsplat');
    const script=join(here,'gsplat_benchmark.py');
    if(flags.has('trained')){
      const audit=JSON.parse(await readFile(join(trainingDir,'input.json'),'utf8'));
      if(audit.captureHash!==captureHash)throw new Error('Trained checkpoint belongs to a different capture');
    }else{
      await status('train');
      await runTool(python,[script,'train','--dataset',dataset,'--out',trainingDir,'--steps',String(steps),'--init-count',String(count),'--seed',String(seed),'--near',String(original.parameters.near),'--far',String(original.parameters.far)],{logFile:join(out,'training.log'),onOutput:s=>process.stdout.write(s)});
      await writeFile(join(trainingDir,'input.json'),JSON.stringify({captureHash},null,2));
    }
    const training=JSON.parse(await readFile(join(trainingDir,'training.json'),'utf8'));
    const methods=[{name:'ARES surface',bytes:bytes.length,count:geometry.indexCount/3,primitive:'triangle',renders:join(out,'ares'),cpuRenderMs:renderTimes}];
    // Every scheduled checkpoint is retained; evaluation never selects the training endpoint.
    for(const checkpoint of training.checkpoints){
      await status('evaluate-step-'+checkpoint.step);
      const modelPath=join(trainingDir,checkpoint.model),model=await readModel(modelPath),directory=join(out,'step-'+checkpoint.step);
      await mkdir(directory);
      const formats=[['ply',writeSplatPly,parsePlySplat],['spz',writeSpz,parseSpz],['splat',writeSplatFile,parseSplatFile]];
      for(const [format,encode,decode] of formats){
        const encoded=encode(model),encodedPath=join(directory,'scene.'+format);await writeFile(encodedPath,encoded);
        const start=performance.now(),decoded=decode(await readFile(encodedPath)),decodeMs=performance.now()-start;
        const decodedPath=await writeModel(join(directory,format+'-decoded'),decoded),renders=join(directory,format+'-renders');
        await runTool(python,[script,'evaluate','--dataset',dataset,'--model',decodedPath,'--out',renders],{logFile:join(directory,format+'-evaluation.log')});
        const runtime=JSON.parse(await readFile(join(renders,'render.json'),'utf8'));
        methods.push({name:`gsplat ${checkpoint.step} / ${format.toUpperCase()}`,format,step:checkpoint.step,bytes:encoded.length,
          sha256:hash(encoded),count:decoded.count,primitive:'Gaussian',shDegree:decoded.shDegree,renders,decodeMs,runtime});
      }
    }
    await status('score');
    const spec={dataset,aresCoverage:join(out,'ares'),methods};await writeFile(join(out,'score-input.json'),JSON.stringify(spec,null,2));
    await runTool(python,[script,'score','--spec',join(out,'score-input.json'),'--out',join(out,'comparison.json')],{logFile:join(out,'scoring.log')});
    const report=JSON.parse(await readFile(join(out,'comparison.json'),'utf8'));
    Object.assign(report,{training,captureHash,aresSha256:hash(bytes),source,aresExperiment:original,
      timingScope:'ARES CPU reference rasterizer and gsplat CUDA renderer; separate execution paths'});
    report.methods.forEach(m=>{m.relativeRenders=relative(out,m.renders).replaceAll('\\','/');});
    await writeFile(join(out,'comparison.json'),JSON.stringify(report,null,2)+'\n');
    await writeFile(join(out,'index.html'),comparisonHtml(report));
    await status('complete',{state:'complete'});
    console.log(JSON.stringify(report.methods.map(m=>({name:m.name,bytes:m.bytes,count:m.count,psnr:m.pooledPsnrDb,ssim:m.meanSsim})),null,2));
  }catch(error){await status('failed',{state:'failed',error:error.message});throw error;}
}
if(process.argv[1]&&import.meta.url===pathToFileURL(resolve(process.argv[1])).href)compareMain(process.argv.slice(2)).catch(e=>{console.error('[compare] '+e.message);process.exitCode=1;});
