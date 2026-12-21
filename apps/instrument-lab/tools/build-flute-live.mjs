// Build the interactive page alone, or beside a hosted recital via
// build-flute.mjs --site. Supply the compiled live-noise cdylib.
import { build } from 'vite';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { LiveVoice, packetSize } from '../src/flutePlayer.mjs';

const root=fileURLToPath(new URL('../',import.meta.url));

export async function buildKeyboard(outDir){
  const bytes=readFileSync(process.env.FLUTE_WASM||resolve(root,'../../crates/fs-jet-column-live/target/wasm32-unknown-unknown/release/fs_jet_column_live.wasm'));
  const module=new WebAssembly.Module(bytes);
  const exports=WebAssembly.Module.exports(module).map(e=>e.name);
  if(WebAssembly.Module.imports(module).length||!['buffer','setup','render','touch','live_noise'].every(k=>exports.includes(k)))
    throw Error('Build the self-contained flute engine with --features live-noise');
  // The first touch-enabled engine returned zero for unknown buffers.
  // A Float32Array at that address would silently read unrelated memory.
  const engine=new WebAssembly.Instance(module).exports;
  if(!engine.buffer(7)||!engine.buffer(8))
    throw Error('Rebuild the live flute engine with fingertip force and posture outputs');
  const wasm='flute-'+createHash('sha256').update(bytes).digest('hex').slice(0,16)+'.wasm';
  const card=JSON.parse(execFileSync('python3',[resolve(root,'tools/flute_live.py')],{encoding:'utf8'}));
  card.packetSize=packetSize;
  card.posture=Array.from(new LiveVoice(module,card).posture);
  const {output}=await build({
    root,base:'./',publicDir:false,configFile:false,logLevel:'warn',
    define:{__FLUTE_WASM__:JSON.stringify('./'+wasm),__FLUTE_INSTRUMENT__:JSON.stringify(card)},
    build:{write:false,outDir,emptyOutDir:false,assetsInlineLimit:0,
      rolldownOptions:{input:resolve(root,'flute-live.html')}},
  });
  mkdirSync(outDir);
  const paths=[];
  function save(name,contents){
    writeFileSync(resolve(outDir,name),contents,{flag:'wx'});
    paths.push(name);
  }
  mkdirSync(resolve(outDir,'assets'));
  save(wasm,bytes);
  for(const file of output){
    save(file.fileName==='flute-live.html'?'index.html':file.fileName,
         file.type==='chunk'?file.code:file.source);
  }
  return paths;
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url))
  console.log(await buildKeyboard(resolve(process.argv[2])));
