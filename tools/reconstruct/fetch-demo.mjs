import {mkdir,readFile,writeFile,rename} from 'node:fs/promises';
import {resolve,join,basename} from 'node:path';
import {hash} from './dataset.mjs';

const revision='461701c17e83c3f4d2481db32315aa7df703d2f8',repository='nerfstudioteam/datasets';
const args=process.argv.slice(2);
if(args.includes('--help')){
  console.log('node tools/reconstruct/fetch-demo.mjs --out <cache-directory> [--scene poster|dozer] [--views 48] [--image-scale 1|2|4|8]');
  process.exit(0);
}
try{
  const flags=new Map();
  for(let i=0;i<args.length;i+=2){const k=args[i].slice(2);if(!args[i].startsWith('--')||!['out','scene','views','image-scale'].includes(k)||flags.has(k)||!args[i+1])throw new Error(`Invalid argument ${args[i]}`);flags.set(k,args[i+1]);}
  if(!flags.has('out'))throw new Error('--out is required');
  const scene=flags.get('scene')??'poster',count=Number(flags.get('views')??48);
  if(!['dozer','poster'].includes(scene)||!Number.isInteger(count)||count<4||count>100)throw new Error('Expected dozer|poster and 4..100 views');
  const imageScale=Number(flags.get('image-scale')??8);
  if(![1,2,4,8].includes(imageScale))throw new Error('image-scale must be 1, 2, 4, or 8');
  const imageDirectory=imageScale===1?'images':`images_${imageScale}`;
  const out=resolve(flags.get('out')),images=join(out,imageDirectory);await mkdir(images,{recursive:true});
  const request=async url=>{
    const response=await fetch(url,{signal:AbortSignal.timeout(60000)});
    if(!response.ok)throw new Error(`HTTP ${response.status}: ${url}`);
    return response;
  };
  const info=await (await request(`https://huggingface.co/api/datasets/${repository}/revision/${revision}`)).json();
  if(info.sha!==revision)throw new Error('Dataset revision differs from the pinned revision');
  const prefix=`${scene}/${imageDirectory}/`,available=new Set(info.siblings.filter(f=>f.rfilename.startsWith(prefix)).map(f=>f.rfilename.slice(prefix.length)).filter(n=>!n.includes('/')));
  const source=Buffer.from(await (await request(`https://huggingface.co/datasets/${repository}/resolve/${revision}/${scene}/transforms.json`)).arrayBuffer());
  const meta=JSON.parse(source),registered=meta.frames.length;
  const matched=meta.frames.filter(f=>available.has(basename(f.file_path)));
  const n=Math.min(count,matched.length);
  if(n<4)throw new Error('Archive has too few calibrated images');
  const selected=Array.from({length:n},(_,i)=>matched[Math.floor(i*matched.length/n)]);
  const hashes={};let next=0;
  await Promise.all(Array.from({length:4},async()=>{
    while(next<selected.length){
      const index=next++,name=basename(selected[index].file_path),dest=join(images,name);
      // Cached entries are tied to this pinned source by their recorded digest.
      let bytes;try{
        const old=JSON.parse(await readFile(join(out,'download.json'),'utf8'));
        if(old.revision===revision&&old.scene===scene&&(old.imageScale??8)===imageScale){const candidate=await readFile(dest);if(old.hashes[name]===hash(candidate))bytes=candidate;}
      }catch{}
      if(!bytes){
        bytes=Buffer.from(await (await request(`https://huggingface.co/datasets/${repository}/resolve/${revision}/${prefix}${encodeURIComponent(name)}`)).arrayBuffer());
        if(bytes.length>20*1024*1024)throw new Error('Unexpectedly large reduced-resolution image');
        await writeFile(dest+'.download',bytes);await rename(dest+'.download',dest);
      }
      hashes[name]=hash(bytes);console.log(`[dataset] ${index+1}/${n} ${name}`);
    }
  }));
  meta.frames=selected.map(f=>({...f,file_path:`${imageDirectory}/${basename(f.file_path)}`}));
  meta.ares_source={repository,revision,scene,imageScale,originalRegisteredViews:registered,availableImages:matched.length,selectedImages:n,sourceCalibrationSha256:hash(source)};
  await writeFile(join(out,'transforms.json'),JSON.stringify(meta,null,2)+'\n');
  await writeFile(join(out,'download.json'),JSON.stringify({...meta.ares_source,hashes},null,2)+'\n');
  console.log(`Prepared ${join(out,'transforms.json')}`);
}catch(error){console.error(`[dataset] ${error.message}`);process.exitCode=1;}
