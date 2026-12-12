import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,readFile,mkdir} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join,resolve} from 'node:path';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {parsePpm,resizeView,undistort,splitViews,writeDataset,loadDataset} from './dataset.mjs';
import {nerfstudioCameras,colmapCameras,quaternionMatrix} from './calibration.mjs';
import {project,imageMetrics} from './surface.mjs';
import {syntheticCapture,occlusionCapture} from './fixture.mjs';
import {reconstructMultiple,packAtlases,selectSupport} from './multiview.mjs';
import {runExperiment} from './experiment.mjs';
import {calibrationPlan,runTool} from './capture.mjs';

test('PPM decoding preserves binary whitespace pixels and rejects dimension mismatch',()=>{
  const pixels=Buffer.alloc(8*8*3,35);pixels[0]=10;pixels[1]=32;
  const ppm=Buffer.concat([Buffer.from('P6\n# comment\n8 8\n255\n'),pixels]);
  assert.deepEqual(parsePpm(ppm).rgb,new Uint8Array(pixels));
  assert.throws(()=>parsePpm(ppm.subarray(0,-1)),/length/);
});

test('pixel-centre resizing preserves the ray and undistortion preserves an identity camera',()=>{
  const v=syntheticCapture(64,48).views[0],small=resizeView(v,32),p=[.1,.2,2];
  const a=project(v,p),b=project(small,p);
  assert.ok(Math.abs(b[0]-((a[0]+.5)/2-.5))<1e-10);
  assert.ok(Math.abs(b[1]-((a[1]+.5)/2-.5))<1e-10);
  const identity=undistort(v);
  assert.deepEqual(identity.rgb,v.rgb);assert.ok(identity.mask.every(x=>x===1));
  const warped=undistort(v,{k1:.5});assert.ok(warped.mask.some(x=>x===0));
  assert.throws(()=>undistort(v,{k4:1}),/Unsupported/);
});

test('fisheye rectification agrees with the analytic equidistant projection',()=>{
  const width=41,height=31,rgb=new Uint8Array(width*height*3);
  for(let y=0;y<height;y++)for(let x=0;x<width;x++)rgb.fill(x*5,(y*width+x)*3,(y*width+x)*3+3);
  const v={width,height,rgb,fx:10,fy:10,cx:20,cy:15};
  const output=undistort(v,{model:'OPENCV_FISHEYE'});
  // At output x=30 the ideal ray has x/z=1; the source coordinate is 20+10*pi/4.
  const expected=Math.round((20+10*Math.PI/4)*5);
  assert.equal(output.rgb[(15*width+30)*3],expected);
  assert.equal(output.rgb[(15*width+20)*3],100);
});

test('COLMAP and Blender cameras agree on independently known projections',()=>{
  const cameras='1 PINHOLE 100 80 100 120 50 40\n';
  const images='3 1 0 0 0 -1 0 0 1 image with spaces.png\n\n7 1 0 0 0 -2 0 0 1 second.png\n1 2 -1\n';
  const c=colmapCameras(cameras,images);
  assert.equal(c.length,2);assert.equal(c[0].image,'image with spaces.png');
  assert.deepEqual(project(c[0],[1,0,2]),[49.5,39.5,2]);
  const meta={w:100,h:80,fl_x:100,fl_y:120,cx:50,cy:40,frames:[{file_path:'one.png',transform_matrix:[[1,0,0,1],[0,-1,0,0],[0,0,-1,0],[0,0,0,1]]}]};
  assert.deepEqual(project(nerfstudioCameras(meta)[0],[1,0,2]),[49.5,39.5,2]);
  assert.deepEqual(quaternionMatrix([2,0,0,0]),[1,0,0,0,1,0,0,0,1]);
  assert.throws(()=>colmapCameras('1 OPENCV_FISHEYE 100 80 1 1 1 1 0 0 0 0',images),/Unsupported/);
});

test('atlas placement retains pixel centres and border texels',()=>{
  const refs=syntheticCapture(32,24).views.slice(0,3),{atlas,tiles}=packAtlases(refs);
  for(let i=0;i<refs.length;i++){
    const {x,y}=tiles[i],first=(y*atlas.width+x)*3;
    assert.deepEqual(atlas.rgb.subarray(first,first+3),refs[i].rgb.subarray(0,3));
    assert.deepEqual(atlas.rgb.subarray(first-3,first),refs[i].rgb.subarray(0,3));
  }
});

test('multiview expands synthetic coverage while preserving held-out isolation',async()=>{
  const {views}=syntheticCapture(64,48);
  const single=await runExperiment(views,{mode:'single',step:3});
  const multi=await runExperiment(views,{mode:'multi',step:3});
  assert.ok(multi.report.heldOut[0].decodedAres.coverage>single.report.heldOut[0].decodedAres.coverage);
  assert.ok(multi.report.heldOut[0].decodedAres.coveredPsnrDb>35);
  assert.ok(multi.result.stats.overlapRejected>0);
  const poisoned=views.map(v=>v.split==='test'?{...v,rgb:new Uint8Array(v.rgb.length).fill(255)}:v);
  const other=reconstructMultiple(poisoned,{step:3});
  assert.deepEqual(other.frame,multi.result.frame);assert.deepEqual(other.atlas,multi.result.atlas);
  assert.ok(selectSupport(views,views[0]).every(v=>v.split==='train'));
});

test('occlusion fixture retains separate surfaces after multiview reconstruction',async()=>{
  const {views,truth}=occlusionCapture(64,48);
  const r=await runExperiment(views,{mode:'multi',near:1.2,far:3,planes:96,step:3});
  const metric=r.report.heldOut[0].decodedAres;
  assert.ok(metric.coverage>.6);assert.ok(metric.coveredPsnrDb>30);
  const render=r.renders[0],target=truth.get('view-5');let error=0,n=0;
  for(let i=0;i<target.length;i++)if(Number.isFinite(render.depth[i])){error+=(render.depth[i]-target[i])**2;n++;}
  assert.ok(Math.sqrt(error/n)<.15,'Depth must preserve the foreground/background separation');
});

test('saved dataset retains masks and the CLI writes a completed native reconstruction job',async()=>{
  const temp=await mkdtemp(join(tmpdir(),'ares-reconstruction-'));
  const views=syntheticCapture(32,24).views.map(v=>({...v,mask:new Uint8Array(v.width*v.height).fill(1)}));
  views[0].mask[0]=0;
  await writeDataset(temp,views,{fixture:'test'});
  const loaded=await loadDataset(join(temp,'capture.json'));
  assert.deepEqual(loaded.views[0].mask,views[0].mask);
  const out=join(temp,'result');
  await promisify(execFile)(process.execPath,[resolve('tools/reconstruct/run.mjs'),'--dataset',join(temp,'capture.json'),'--out',out,'--step','2'],{windowsHide:true});
  const job=JSON.parse(await readFile(join(out,'job.json'),'utf8'));
  assert.equal(job.state,'complete');assert.ok((await readFile(join(out,'scene.ares'))).length>100);
  const failed=join(temp,'invalid');
  await assert.rejects(promisify(execFile)(process.execPath,[resolve('tools/reconstruct/run.mjs'),'--dataset',join(temp,'capture.json'),'--out',failed,'--near','4','--far','1'],{windowsHide:true}));
  assert.equal(JSON.parse(await readFile(join(failed,'job.json'),'utf8')).state,'failed');
});

test('invalid masked pixels are excluded from the evaluation domain',()=>{
  const target={rgb:new Uint8Array(6).fill(100),mask:new Uint8Array([1,0])};
  const rendered={rgb:new Uint8Array([100,100,100,0,0,0]),depth:new Float32Array([1,Infinity])};
  const metric=imageMetrics(rendered,target);
  assert.equal(metric.coverage,1);assert.equal(metric.evaluatedPixels,1);assert.equal(metric.fullFrameBlackBackgroundPsnrDb,null);
  assert.equal(splitViews(Array.from({length:4},(_,i)=>({id:String(i)}))).filter(v=>v.split==='test').length,1);
});

test('capture orchestration uses calibration commands and propagates process failures',async()=>{
  const root=join(tmpdir(),'capture plan'),plan=calibrationPlan(root,join(root,'images'),join(root,'sparse','0'));
  assert.deepEqual(plan.map(p=>p.args[0]),['feature_extractor','exhaustive_matcher','mapper','image_undistorter','model_converter']);
  assert.ok(plan[0].args.includes(join(root,'images')));
  assert.ok(plan[0].args.includes('--ImageReader.single_camera'), 'single_camera enabled by default');
  const multi=calibrationPlan(root,join(root,'images'),join(root,'sparse','0'),192,{singleCamera:false});
  assert.ok(!multi[0].args.includes('--ImageReader.single_camera'), 'multi-camera opt-out respected');
  await runTool(process.execPath,['-e','process.exit(0)']);
  await assert.rejects(runTool(process.execPath,['-e','process.exit(7)']),/exited 7/);
});
