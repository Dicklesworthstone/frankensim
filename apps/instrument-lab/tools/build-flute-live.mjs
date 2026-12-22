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

// The recital and the keyboard page share one card. Its images are hosted
// beside the recital, under names that change with their contents.
export function shareCard(){
  return Object.fromEntries([['opengraph-image',630],['twitter-image',600]].map(([name,height])=>{
    const png=readFileSync(resolve(root,'share/flute',name+'.png'));
    if(png.length<33||png.toString('hex',0,8)!=='89504e470d0a1a0a'||
       png.readUInt32BE(16)!==1200||png.readUInt32BE(20)!==height)
      throw Error('Invalid flute share image '+name);
    return [name,{png,path:name+'-'+createHash('sha256').update(png).digest('hex').slice(0,12)+'.png'}];
  }));
}
export function shareTags(url,title,description){
  const site='https://frankensim.org/flute/',card=shareCard();
  const alt='Silver flute keys over teal and amber pressure waves, with the opening notes of Bach’s Allemande and the high C highlighted.';
  return `<meta property="og:type" content="website">
<meta property="og:site_name" content="FrankenSim">
<meta property="og:url" content="${url}">
<meta property="og:title" content="${title}">
<meta property="og:description" content="${description}">
<meta property="og:image" content="${site+card['opengraph-image'].path}">
<meta property="og:image:type" content="image/png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="${alt}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="${title}">
<meta name="twitter:description" content="${description}">
<meta name="twitter:image" content="${site+card['twitter-image'].path}">
<meta name="twitter:image:alt" content="${alt}">
</head>`;
}
function keyboardHead(page){
  const read=pattern=>{
    const found=pattern.exec(page);
    if(!found)throw Error('Missing keyboard page head '+pattern);
    return found[1];
  };
  return page.replace('</head>',()=>shareTags(read(/<link rel="canonical" href="([^"]+)">/),
    read(/<title>([^<]+)<\/title>/),read(/<meta name="description" content="([^"]+)">/)));
}

export async function buildKeyboard(outDir){
  const bytes=readFileSync(process.env.FLUTE_WASM||resolve(root,'../../crates/fs-jet-column-live/target/wasm32-unknown-unknown/release/fs_jet_column_live.wasm'));
  const module=new WebAssembly.Module(bytes);
  const exports=WebAssembly.Module.exports(module).map(e=>e.name);
  if(WebAssembly.Module.imports(module).length||!['buffer','setup','render','touch','breathe','live_noise'].every(k=>exports.includes(k)))
    throw Error('Build the self-contained flute engine with --features live-noise');
  // The first touch-enabled engine returned zero for unknown buffers.
  // A Float32Array at that address would silently read unrelated memory.
  const engine=new WebAssembly.Instance(module).exports;
  if(![7,8,9,10,11,12,13,14,15].every(id=>engine.buffer(id)))
    throw Error('Rebuild the live flute engine with finger travel, breath and cover buffers');
  const wasm='flute-'+createHash('sha256').update(bytes).digest('hex').slice(0,16)+'.wasm';
  const card=JSON.parse(execFileSync('python3',[resolve(root,'tools/flute_live.py')],{encoding:'utf8'}));
  card.packetSize=packetSize;
  const player=new LiveVoice(module,card);
  if(!(player.oral[10]>0&&player.oral[11]>0&&Math.abs(player.oral[10]+player.oral[11]-card.body[1])<1e-8))
    throw Error('Rebuild the live flute engine for the two lung compartments');
  card.posture=[...player.posture,...player.oral];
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
    if(file.fileName==='flute-live.html')save('index.html',keyboardHead(String(file.source)));
    else save(file.fileName,file.type==='chunk'?file.code:file.source);
  }
  return paths;
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url))
  console.log(await buildKeyboard(resolve(process.argv[2])));
