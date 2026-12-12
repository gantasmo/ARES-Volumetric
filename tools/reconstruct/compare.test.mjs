import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,readFile,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {emptySplatFrame,writeSpz,parseSpz} from '@ares/encoder';
import {readModel,writeModel,validateInput,comparisonHtml} from './compare.mjs';
import {syntheticCapture} from './fixture.mjs';
import {hash} from './dataset.mjs';

test('comparison rejects changed observations and changed train/test assignment',()=>{
  const {views}=syntheticCapture(32,24);
  const report={sourceImages:views.map(({id,split,width,height})=>({id,split,width,height})),
    inputHashes:views.map(v=>({id:v.id,rgbSha256:hash(v.rgb),maskSha256:null}))};
  validateInput(report,views);
  assert.throws(()=>validateInput(report,views.map((v,i)=>i? v:{...v,rgb:new Uint8Array(v.rgb.length)})),/differs/);
  assert.throws(()=>validateInput(report,views.map((v,i)=>i? v:{...v,split:'test'})),/differs/);
});

test('GPU exchange preserves SPZ decoded attributes and rejects truncated arrays',async()=>{
  const dir=await mkdtemp(join(tmpdir(),'ares-comparison-')),f=emptySplatFrame(2,3);
  f.positions.set([.1,.2,2,1,-1,3]);f.scales.fill(.02);f.opacities.fill(.8);f.colors.fill(.4);f.rotations.set([0,0,0,1,0,1,0,0]);f.sh.fill(.1);
  const decoded=parseSpz(writeSpz(f)),path=await writeModel(dir,decoded),loaded=await readModel(path);
  for(const name of ['positions','rotations','scales','opacities','colors','sh'])assert.deepEqual(loaded[name],decoded[name]);
  await writeFile(join(dir,'positions.f32'),(await readFile(join(dir,'positions.f32'))).subarray(0,4));
  await assert.rejects(readModel(path),/length/);
});

test('comparison viewer escapes model labels and carries relative image paths',()=>{
  const html=comparisonHtml({methods:[{name:'<script>bad</script>',bytes:100,count:1,pooledPsnrDb:20,meanSsim:.8,relativeRenders:'ares',views:[{id:'1'}]}]});
  assert.ok(!html.includes('<script>bad</script>'));assert.ok(html.includes('&lt;script&gt;'));assert.ok(html.includes('targets/view-'));
});
