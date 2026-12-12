import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {dirname,join,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {build} from 'esbuild';
import {muxVolume} from '@ares/encoder';
import {Demuxer,decodeVolumeBlock,meshoptReady} from '@ares/core';
import {loadDataset,writeDataset,hash} from './dataset.mjs';
import {runTool} from './capture.mjs';

const here=dirname(fileURLToPath(import.meta.url)),args=process.argv.slice(2);
if(args.includes('--help')){console.log('node tools/reconstruct/volume.mjs --dataset capture.json --out <new-directory> [--steps 3000 --resolution 128 --near 1 --far 6] [--trained <volume-directory>] [--python <executable>]');process.exit(0);}
let out;
try{
  const flags=new Map();for(let i=0;i<args.length;i+=2){const k=args[i].slice(2);if(!args[i].startsWith('--')||!['dataset','out','steps','resolution','near','far','batch','samples','seed','trained','python'].includes(k)||flags.has(k)||!args[i+1])throw new Error('Invalid argument '+args[i]);flags.set(k,args[i+1]);}
  if(!flags.has('dataset')||!flags.has('out'))throw new Error('--dataset and --out are required');
  out=resolve(flags.get('out'));await mkdir(dirname(out),{recursive:true});await mkdir(out);
  const state=async(stage)=>{console.log('[volume] '+stage);await writeFile(join(out,'job.json'),JSON.stringify({state:stage==='complete'?'complete':'running',stage,updatedAt:new Date().toISOString()},null,2));};
  await state('capture');const {views,source}=await loadDataset(resolve(flags.get('dataset')),{maxSide:4096});
  await mkdir(join(out,'capture'));await writeDataset(join(out,'capture'),views,source);
  const dataset=join(out,'capture','capture.json'),python=flags.get('python')??join(here,'output','gsplat-env','Scripts','python.exe');
  const trained=flags.has('trained')?resolve(flags.get('trained')):join(out,'trained');
  if(!flags.has('trained')){
    await state('optimize-volume');const command=[join(here,'volume_train.py'),'train','--dataset',dataset,'--out',trained];
    for(const k of ['steps','resolution','near','far','batch','samples','seed'])if(flags.has(k))command.push('--'+k,flags.get(k));
    await runTool(python,command,{logFile:join(out,'training.log'),onOutput:s=>process.stdout.write(s)});
  }
  await state('encode');const meta=JSON.parse(await readFile(join(trained,'volume.json'),'utf8'));
  const volume={dimensions:meta.dimensions,densityMax:meta.densityMax,rgba:new Uint8Array(await readFile(join(trained,meta.data)))};
  if(meta.coordinates!=='ares-world'||meta.order!=='zyx-rgba')throw new Error('Unexpected volume coordinate convention');
  const bytes=await muxVolume(volume,{min:meta.min,max:meta.max},{title:'ARES direct volumetric reconstruction',method:'direct-voxel-rgb-density',trainingViews:meta.training.trainingViews.join(',')});
  await writeFile(join(out,'scene.ares'),bytes);
  // Evaluation reads the actual geometry block decoded from the completed ARES file.
  await meshoptReady();const file=Demuxer.parse(await readFile(join(out,'scene.ares'))),chunk=Demuxer.chunkAt(file,file.gopIndex[0]);
  const decoded=decodeVolumeBlock(Demuxer.geometryBlocks(file,chunk)[0].data);
  await mkdir(join(out,'decoded'));await writeFile(join(out,'decoded','volume.rgba'),decoded.rgba);
  await writeFile(join(out,'decoded','volume.json'),JSON.stringify({...meta,dimensions:decoded.dimensions,densityMax:decoded.densityMax,min:chunk.gopAabb.min,max:chunk.gopAabb.max,data:'volume.rgba'},null,2));
  await state('evaluate');
  await runTool(python,[join(here,'volume_train.py'),'evaluate','--dataset',dataset,'--volume',join(out,'decoded','volume.json'),'--out',join(out,'evaluation')],{logFile:join(out,'evaluation.log')});
  await state('viewer');
  const bundled=await build({entryPoints:[join(here,'volume-viewer.mjs')],bundle:true,format:'esm',platform:'browser',write:false,minify:true});
  const config=JSON.stringify({bytes:Buffer.from(bytes).toString('base64'),views:views.map(({rgb,mask,...v})=>v)}).replaceAll('<','\\u003c');
  const html=`<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>ARES 3D volume</title><style>body{margin:0;background:#101820;color:#edf3f8;font:15px system-ui}header{padding:14px 24px;display:flex;align-items:center;gap:14px;flex-wrap:wrap}h1{font-size:20px;margin:0}button,select{padding:9px;background:#253744;color:inherit;border:1px solid #536b7c;border-radius:5px}canvas{width:100vw;height:calc(100vh - 150px);display:block;touch-action:none;object-fit:contain;background:black}footer{padding:12px 24px;color:#aec1ce}#status{margin-left:auto}</style><header><h1>ARES 3D volume</h1><select id="camera"></select><button id="orbit">Orbit scene</button><button id="frame">Frame volume</button><label>Ray samples <input id="samples" type="range" min="64" max="768" step="64" value="384"></label><span id="status">Loading volume…</span></header><canvas></canvas><footer>Drag to orbit. Scroll to zoom. Shift-drag to pan. Camera presets return to calibrated viewpoints. <a href="scene.ares" style="color:#9fd5ff">ARES scene</a></footer><script>window.__ARES_VOLUME__=${config};</script><script type="module">${bundled.outputFiles[0].text.replaceAll('</script','<\\/script')}</script>`;
  await writeFile(join(out,'index.html'),html);
  const evaluation=JSON.parse(await readFile(join(out,'evaluation','evaluation.json'),'utf8'));
  const report={schema:'ares-volume-reconstruction-v1',aresBytes:bytes.length,aresSha256:hash(bytes),decodedBytes:decoded.rgba.length,dimensions:decoded.dimensions,source,training:meta.training,evaluation};
  await writeFile(join(out,'report.json'),JSON.stringify(report,null,2)+'\n');await state('complete');console.log(JSON.stringify(report.evaluation,null,2));
}catch(error){if(out)await writeFile(join(out,'job.json'),JSON.stringify({state:'failed',error:error.message},null,2)).catch(()=>{});console.error('[volume] '+error.message);process.exitCode=1;}
