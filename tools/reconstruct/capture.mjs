import { mkdir, readdir, copyFile, writeFile, stat } from 'node:fs/promises';
import { createWriteStream, existsSync } from 'node:fs';
import { resolve, join, extname, dirname, delimiter } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { spawn } from 'node:child_process';
import { ffmpegPath } from '@ares/encoder';

/** External tools receive argument arrays. Each stage owns a log file. */
export function runTool(executable,args,{logFile,signal,onOutput,env}={}){
  return new Promise((done,fail)=>{
    if(/\.(bat|cmd)$/i.test(executable)){fail(new Error('COLMAP must point to its executable; configure its bin directory on PATH'));return;}
    const log=logFile?createWriteStream(logFile):null;
    const child=spawn(executable,args,{windowsHide:true,stdio:['ignore','pipe','pipe'],signal,env});
    let tail='',settled=false;
    const finish=(error)=>{if(settled)return;settled=true;log?.end();error?fail(error):done();};
    log?.on('error',error=>{child.kill();finish(error);});
    for(const stream of [child.stdout,child.stderr])stream.on('data',data=>{log?.write(data);tail=(tail+data).slice(-3000);onOutput?.(String(data));});
    child.on('error',finish);
    child.on('close',code=>finish(code===0?null:new Error(`${executable} exited ${code}: ${tail}`)));
  });
}

export function colmapRuntime(explicit){
  const bundled=fileURLToPath(new URL('../bin/colmap/4.2.1/bin/colmap.exe',import.meta.url));
  const executable=explicit??process.env.COLMAP??(process.platform==='win32'&&existsSync(bundled)?bundled:'colmap');
  const env={...process.env};
  if(existsSync(executable)){
    const bin=dirname(resolve(executable)),plugins=join(dirname(bin),'plugins');
    const pathKey=Object.keys(env).find(k=>k.toLowerCase()==='path')??'PATH';
    env[pathKey]=bin+delimiter+(env[pathKey]??'');
    if(existsSync(plugins))env.QT_PLUGIN_PATH=plugins+(env.QT_PLUGIN_PATH?delimiter+env.QT_PLUGIN_PATH:'');
  }
  return {executable,env};
}

export function calibrationPlan(root,imagePath,modelPath,maxSide=192,{singleCamera=true}={}){
  const database=join(root,'database.db'),sparse=join(root,'sparse'),undistorted=join(root,'undistorted'),text=join(root,'model-text');
  const featureArgs=['feature_extractor','--database_path',database,'--image_path',imagePath,'--ImageReader.camera_model','OPENCV'];
  if(singleCamera)featureArgs.push('--ImageReader.single_camera','1');
  return [
    {name:'features',args:featureArgs},
    {name:'matching',args:['exhaustive_matcher','--database_path',database]},
    {name:'camera-poses',args:['mapper','--database_path',database,'--image_path',imagePath,'--output_path',sparse]},
    {name:'undistortion',args:['image_undistorter','--image_path',imagePath,'--input_path',modelPath,'--output_path',undistorted,'--output_type','COLMAP','--max_image_size',String(maxSide)]},
    {name:'calibration-export',args:['model_converter','--input_path',join(undistorted,'sparse'),'--output_path',text,'--output_type','TXT']},
  ];
}

export async function captureMain(args){
  const help=`ARES capture pipeline
  node tools/reconstruct/capture.mjs --photos <directory> --out <new-job-directory>
  node tools/reconstruct/capture.mjs --video <file> --out <new-job-directory>
  Options: --colmap-exe <executable> --max-images 80 --fps 2 --max-side 192
           --near 1 --far 4 --planes 96 --step 4 --references 6 --max-cost 0.001
           --multi-camera (disable shared single-camera intrinsics for mixed-device photo sets)
  COLMAP supplies camera calibration. ARES estimates the output surface.
  Job progress and external-tool logs are written into the output directory.`;
  if(args.includes('--help')){console.log(help);return;}
  const flags=new Map(),allowed=['photos','video','out','colmap-exe','max-images','fps','max-side','near','far','planes','step','references','max-cost','multi-camera'];
  for(let i=0;i<args.length;i++){
    const k=args[i].slice(2);
    if(!args[i].startsWith('--')||!allowed.includes(k)||flags.has(k))throw new Error(`Invalid argument ${args[i]}`);
    if(k==='multi-camera'){flags.set(k,'1');continue;}
    if(!args[i+1]||args[i+1].startsWith('--'))throw new Error(`Invalid argument ${args[i]}`);
    flags.set(k,args[++i]);
  }
  if(flags.has('photos')===flags.has('video')||!flags.has('out'))throw new Error(help);
  const maxImages=Number(flags.get('max-images')??80),fps=Number(flags.get('fps')??2),maxSide=Number(flags.get('max-side')??192);
  if(!Number.isInteger(maxImages)||maxImages<4||maxImages>512||!Number.isFinite(fps)||fps<=0||fps>30||!Number.isInteger(maxSide)||maxSide<32||maxSide>1024)throw new Error('Invalid capture dimensions or sampling settings');
  const {executable:colmap,env:colmapEnv}=colmapRuntime(flags.get('colmap-exe'));
  try{await runTool(colmap,['-h'],{env:colmapEnv});}catch(error){throw new Error(`Camera calibration requires COLMAP. Set COLMAP to its executable or pass --colmap-exe. ${error.message}`);}
  await runTool(ffmpegPath(),['-version']);
  const out=resolve(flags.get('out')),images=join(out,'images'),controller=new AbortController();
  await mkdir(dirname(out),{recursive:true});await mkdir(out);await mkdir(images);await mkdir(join(out,'sparse'));await mkdir(join(out,'model-text'));await mkdir(join(out,'logs'));
  let stage='images';const startedAt=new Date().toISOString();
  const state=async(state,extra={})=>writeFile(join(out,'capture-job.json'),JSON.stringify({state,stage,startedAt,updatedAt:new Date().toISOString(),...extra},null,2)+'\n');
  const interrupt=()=>controller.abort();process.once('SIGINT',interrupt);process.once('SIGTERM',interrupt);
  try{
    await state('running');
    if(flags.has('video')){
      await runTool(ffmpegPath(),['-v','warning','-i',resolve(flags.get('video')),'-vf',`fps=${fps}`,'-frames:v',String(maxImages),join(images,'frame-%06d.png')],{logFile:join(out,'logs','images.log'),signal:controller.signal});
    }else{
      const source=resolve(flags.get('photos'));
      const names=(await readdir(source,{withFileTypes:true})).filter(e=>e.isFile()&&/\.(png|jpe?g|tiff?|webp)$/i.test(e.name)).map(e=>e.name).sort((a,b)=>a.localeCompare(b,undefined,{numeric:true}));
      const count=Math.min(maxImages,names.length);
      if(count<4)throw new Error('At least four photographs are required');
      for(let i=0;i<count;i++){const name=names[Math.floor(i*names.length/count)];await copyFile(join(source,name),join(images,`image-${String(i).padStart(6,'0')}${extname(name)}`));}
    }
    if((await readdir(images)).length<4)throw new Error('Video sampling produced fewer than four frames');
    const singleCamera=flags.has('video')||!flags.has('multi-camera');
    let plan=calibrationPlan(out,images,join(out,'sparse','0'),maxSide,{singleCamera});
    for(let i=0;i<plan.length;i++){
      stage=plan[i].name;console.log(`[capture] ${stage}`);await state('running');
      await runTool(colmap,plan[i].args,{logFile:join(out,'logs',`${stage}.log`),signal:controller.signal,env:colmapEnv});
      if(stage==='camera-poses'){
        const candidates=[];
        for(const e of await readdir(join(out,'sparse'),{withFileTypes:true}))if(e.isDirectory()){
          const path=join(out,'sparse',e.name);try{candidates.push({path,size:(await stat(join(path,'images.bin'))).size});}catch{}
        }
        candidates.sort((a,b)=>b.size-a.size);
        if(!candidates.length)throw new Error('COLMAP produced no registered camera model');
        plan=calibrationPlan(out,images,candidates[0].path,maxSide,{singleCamera});
      }
    }
    stage='ares-reconstruction';await state('running');
    const runArgs=[fileURLToPath(new URL('./run.mjs',import.meta.url)),'--colmap',join(out,'model-text'),'--images',join(out,'undistorted','images'),'--out',join(out,'result'),'--max-side',String(maxSide),'--max-views',String(maxImages)];
    for(const k of ['near','far','planes','step','references','max-cost'])if(flags.has(k))runArgs.push(`--${k}`,flags.get(k));
    await runTool(process.execPath,runArgs,{logFile:join(out,'logs','reconstruction.log'),signal:controller.signal,onOutput:s=>process.stdout.write(s)});
    stage='complete';await state('complete',{scene:join(out,'result','scene.ares')});
  }catch(error){await state(controller.signal.aborted?'cancelled':'failed',{error:error.message});throw error;}
  finally{process.removeListener('SIGINT',interrupt);process.removeListener('SIGTERM',interrupt);}
}
if(process.argv[1]&&import.meta.url===pathToFileURL(resolve(process.argv[1])).href){captureMain(process.argv.slice(2)).catch(error=>{console.error(`[capture] ${error.message}`);process.exitCode=1;});}
