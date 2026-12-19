// Standalone bundle. Keep takes outside the repository and fail closed on drift.
import { build } from 'vite';
import { createHash } from 'node:crypto';
import { readFileSync, mkdirSync, writeFileSync, copyFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root=fileURLToPath(new URL('../',import.meta.url));
const [warm,cold,output]=process.argv.slice(2);
if(!output) throw Error('Give warm and cold exports and a new output folder');
const outDir=resolve(output);
const inputs={warm,cold}, bindings={};
const raw={};
for(const [id,folder] of Object.entries(inputs)){
  const binding=JSON.parse(readFileSync(resolve(folder,'take.json'),'utf8'));
  for(const [key,name] of [['data','air.bin'],['audio','air.flac']]){
    const contents=readFileSync(resolve(folder,name));
    if(createHash('sha256').update(contents).digest('hex')!==binding[key])throw Error('Wrong file '+name);
    raw[id+'/'+name]=contents;
  }
  bindings[id]=binding;
}
if(bindings.warm.controls!==bindings.cold.controls)throw Error('Different gestures');
const {output:files}=await build({
  root,configFile:false,base:'./',publicDir:false,logLevel:'warn',
  define:{__FLUTE__:JSON.stringify(bindings)},
  build:{write:false,outDir,emptyOutDir:false,assetsInlineLimit:200000,
    rolldownOptions:{input:resolve(root,'flute.html'),output:{codeSplitting:false}}},
});
if(!files.some(x=>x.type==='chunk'&&Object.keys(x.modules).some(m=>m.endsWith('franken_threed/tools/ingest/three_renderer.mjs'))))
  throw Error('FrankenThreeD sibling required');
mkdirSync(outDir);
const save=(path,bytes)=>{
  mkdirSync(dirname(resolve(outDir,path)),{recursive:true});
  writeFileSync(resolve(outDir,path),bytes,{flag:'wx'});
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
copyFileSync(resolve(root,'../../../franken_threed/LICENSE'),resolve(outDir,'franken_threed-LICENSE.txt'));
for(const pkg of ['three','@fontsource-variable/inter','@fontsource-variable/fraunces'])
  copyFileSync(resolve(root,'node_modules',pkg,'LICENSE'),resolve(outDir,pkg.split('/').at(-1)+'-LICENSE.txt'));
// Local file:// edition. Same hashes and playback path, no server required.
if(!js||!css||!html)throw Error('Incomplete build');
const inline=Object.entries(raw).map(([key,data])=>
  '<script type="application/octet-stream" id="'+key+'">'+data.toString('base64')+'</script>').join('');
const standalone=html.replace(/<script type="module"[^>]*><\/script>/,'')
  .replace(/<link rel="stylesheet"[^>]*>/,()=>'<style>'+css+'</style>')
  .replace('</body>',()=>inline+'<script type="module">'+js.replace(/<\/script/gi,'<\\/script')+'</script></body>');
save('Allemande.html',standalone);
console.log(outDir,bindings.warm.pcm,bindings.cold.pcm);
