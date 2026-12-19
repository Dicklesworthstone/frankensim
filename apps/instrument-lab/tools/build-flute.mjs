// Standalone bundle. Keep takes outside the repository and fail closed on drift.
import { build } from 'vite';
import { createHash } from 'node:crypto';
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { compatible, loadTrace } from '../src/fluteTrace.ts';

const root=fileURLToPath(new URL('../',import.meta.url));
const [warm,cold,study,gold,ice,sweep,output,...options]=process.argv.slice(2);
if(!output) throw Error('Give silver then gold (warm, cold, study for each) and a new output folder');
const outDir=resolve(output);
const inputs={warm,cold,study,gold,ice,sweep}, bindings={};
const metadata={};
const raw={};
for(const [id,folder] of Object.entries(inputs)){
  const binding=JSON.parse(readFileSync(resolve(folder,'take.json'),'utf8'));
  for(const [expected,name] of [[binding.data,'air.bin'],...binding.mics.map(m=>[m.audio,m.name]),
                                ...binding.pages.map(p=>[p.sha,p.name])]){
    if(!/^(?:air\.bin|(?:head|foot|air|direct)\.flac|lens-\d+\.bin)$/.test(name))throw Error('Unexpected asset');
    const contents=readFileSync(resolve(folder,name));
    if(createHash('sha256').update(contents).digest('hex')!==expected)throw Error('Wrong file '+name);
    if(name==='air.bin'){
      metadata[id]=loadTrace(new Uint8Array(contents).buffer,id,binding).meta;
      if(id!=='warm')compatible(metadata.warm,metadata[id]);
      // Keep every hosted asset below 25 MiB. Verify the concatenated
      // bytes against the original solver package on both load paths.
      binding.parts=[];
      for(let i=0;i<contents.length;i+=16*1024*1024){
        const part=contents.subarray(i,i+16*1024*1024);
        raw[id+'/air-'+binding.parts.length+'.bin']=part;
        binding.parts.push(part.length);
      }
    }else raw[id+'/'+name]=contents;
  }
  bindings[id]=binding;
}
for(const [a,b] of [['warm','cold'],['gold','ice'],['warm','gold'],['cold','ice'],['study','sweep']]){
  const left=bindings[a],right=bindings[b];
  compatible(metadata[a],metadata[b]);
  if(!left.sheet||!right.sheet||!left.motion||!right.motion||
     left.controls!==right.controls||left.motion===right.motion||left.pcm===right.pcm||
     (left.card===right.card)!==(left.sheet===right.sheet))
    throw Error('Unpaired performances');
}
if(bindings.study.sheet!==bindings.warm.sheet||bindings.sweep.sheet!==bindings.gold.sheet)
  throw Error('Study uses a different instrument');
const {output:files}=await build({
  root,configFile:false,base:'./',publicDir:false,logLevel:'warn',
  define:{__FLUTE__:JSON.stringify(bindings)},
  build:{write:false,outDir,emptyOutDir:false,assetsInlineLimit:200000,
    rolldownOptions:{input:resolve(root,'flute.html'),output:{codeSplitting:false}}},
});
if(!files.some(x=>x.type==='chunk'&&Object.keys(x.modules).some(m=>m.endsWith('franken_threed/tools/ingest/three_renderer.mjs'))))
  throw Error('FrankenThreeD sibling required');
mkdirSync(outDir);
const hosted=[];
const save=(path,bytes)=>{
  mkdirSync(dirname(resolve(outDir,path)),{recursive:true});
  writeFileSync(resolve(outDir,path),bytes,{flag:'wx'});
  hosted.push(path);
};
let html,js,css;
for(const file of files){
  const bytes=file.type==='chunk'?file.code:file.source;
  save(file.fileName==='flute.html'?'index.html':file.fileName,bytes);
  if(file.fileName==='flute.html') html=String(bytes);
  if(file.type==='chunk') js=String(bytes);
  if(file.fileName.endsWith('.css')) css=String(bytes);
}
for(const [key,contents] of Object.entries(raw))save(key,contents);
for(const [gas,binding] of Object.entries(bindings)) save(gas+'/take.json',JSON.stringify(binding));
save('franken_threed-LICENSE.txt',readFileSync(resolve(root,'../../../franken_threed/LICENSE')));
for(const pkg of ['three','@fontsource-variable/inter','@fontsource-variable/fraunces'])
  save(pkg.split('/').at(-1)+'-LICENSE.txt',readFileSync(resolve(root,'node_modules',pkg,'LICENSE')));
if(!js||!css||!html)throw Error('Incomplete build');
if(options.includes('--web-only')){
  console.log(JSON.stringify(hosted));
}else{
// The local launcher requests classic scripts on demand. file: forbids
// fetch in most browsers. The web build reads the original bytes directly.
const standalone=html.replace(/<script type="module"[^>]*><\/script>/,'')
  .replace(/<link rel="stylesheet"[^>]*>/,()=>'<style>'+css+'</style>')
  .split('</body>');
const end='<script type="module">'+js.replace(/<\/script/gi,'<\\/script')+'</script></body>'+standalone[1];
save('Allemande.html',standalone[0]+end);
for(const [key,data] of Object.entries(raw))
  save('local/'+key+'.js','document.currentScript.receive("'+data.toString('base64')+'")');
if(options.includes('--portable')){
  const append=s=>writeFileSync(resolve(outDir,'Portable.html'),s,{flag:'a'});
  save('Portable.html',standalone[0]);
  for(const [key,data] of Object.entries(raw))
    append('<script type="application/octet-stream" id="'+key+'">'+data.toString('base64')+'</script>');
  append(end);
}
console.log(outDir,bindings.warm.pcm,bindings.gold.pcm);
}
