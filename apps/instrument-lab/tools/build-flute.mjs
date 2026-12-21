// Standalone bundle. Keep takes outside the repository and fail closed on drift.
import { build } from 'vite';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';
import { compatible, loadTrace } from '../src/fluteTrace.ts';
import { buildKeyboard } from './build-flute-live.mjs';

const root=fileURLToPath(new URL('../',import.meta.url));
const [warm,cold,study,gold,ice,sweep,output,...options]=process.argv.slice(2);
if(!output) throw Error('Give silver then gold (warm, cold, study for each) and a new output folder');
const site=options.includes('--site');
const web=site||options.includes('--web-only');
if(web&&options.includes('--portable'))throw Error('Build the portable player separately');
const outDir=site?resolve(output,'flute'):resolve(output);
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
        // Low bytes, then high bytes. unpackPart in fluteTrace.ts restores them.
        const planes=Buffer.alloc(part.length),low=(part.length+1)>>1;
        for(let k=0;k<part.length;k++)planes[(k&1)*low+(k>>1)]=part[k];
        raw[id+'/air-'+binding.parts.length+'.bin']=gzipSync(planes);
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
const hands=execFileSync('python3',[resolve(root,'tools/flute_live.py'),'--hands',bindings.warm.controls],
  {maxBuffer:24*1024*1024,timeout:180000});
const posture=hands.length?createHash('sha256').update(hands).digest('hex'):'';
if(posture){
  raw['assets/hands-'+posture.slice(0,16)+'.bin']=hands;
  for(const id of ['warm','cold','gold','ice'])bindings[id].hand=posture;
}
const {output:files}=await build({
  root,configFile:false,base:'./',publicDir:false,logLevel:'warn',
  define:{__FLUTE__:JSON.stringify(bindings)},
  build:{write:false,outDir,emptyOutDir:false,assetsInlineLimit:200000,
    rolldownOptions:{input:resolve(root,'flute.html'),output:{codeSplitting:false}}},
});
if(!files.some(x=>x.type==='chunk'&&Object.keys(x.modules).some(m=>m.endsWith('franken_threed/tools/ingest/three_renderer.mjs'))))
  throw Error('FrankenThreeD sibling required');
if(site){
  mkdirSync(resolve(output));
  writeFileSync(resolve(output,'.assetsignore'),'**/._*\n**/.DS_Store\n',{flag:'wx'});
  writeFileSync(resolve(output,'_headers'),'/flute/play/*\n  Cross-Origin-Opener-Policy: same-origin\n  Cross-Origin-Embedder-Policy: require-corp\n',{flag:'wx'});
}
mkdirSync(outDir);
const hosted=[];
if(site){
  const player=await buildKeyboard(resolve(outDir,'play'));
  hosted.push(...player.map(name=>'play/'+name));
}
const save=(path,bytes)=>{
  mkdirSync(dirname(resolve(outDir,path)),{recursive:true});
  writeFileSync(resolve(outDir,path),bytes,{flag:'wx'});
  hosted.push(path);
};
// Social crawlers fetch HTML without starting the player. The Explorer
// copy shares the canonical studio URL. Keep file: players self-contained.
function shareHead(page){
  const url='https://frankensim.org/flute/';
  const card=(name,height)=>{
    const png=readFileSync(resolve(root,'share/flute',name+'.png'));
    if(png.length<33||png.toString('hex',0,8)!=='89504e470d0a1a0a'||
       png.readUInt32BE(16)!==1200||png.readUInt32BE(20)!==height)
      throw Error('Invalid flute share image '+name);
    const path=name+'-'+createHash('sha256').update(png).digest('hex').slice(0,12)+'.png';
    save(path,png);
    return url+path;
  };
  const title='Bach’s Allemande · Flute in 3D · FrankenSim';
  const description='Hear the Allemande from Bach’s Partita in A minor, BWV 1013. Watch the keys move and sound waves spread in 3D, then switch from silver to 14K gold.';
  const alt='Silver flute keys over teal and amber pressure waves, with the opening notes of Bach’s Allemande and the high C highlighted.';
  if(!page.includes('</head>'))throw Error('Missing flute page head');
  return page.replace('</head>',`<link rel="canonical" href="${url}">
<meta name="description" content="${description}">
<meta property="og:type" content="website">
<meta property="og:site_name" content="FrankenSim">
<meta property="og:url" content="${url}">
<meta property="og:title" content="${title}">
<meta property="og:description" content="${description}">
<meta property="og:image" content="${card('opengraph-image',630)}">
<meta property="og:image:type" content="image/png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="${alt}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="${title}">
<meta name="twitter:description" content="${description}">
<meta name="twitter:image" content="${card('twitter-image',600)}">
<meta name="twitter:image:alt" content="${alt}">
</head>`);
}

let html,js,css;
for(const file of files){
  const bytes=file.type==='chunk'?file.code:file.source;
  if(file.fileName==='flute.html'){
    html=String(bytes);
    if(site){
      if(!html.includes('<!--live-flute-->'))throw Error('Missing keyboard link');
      html=html.replace('<!--live-flute-->',`<a class="play-live" href="./play/">
        <svg width="24" height="18" viewBox="0 0 24 18" fill="currentColor" aria-hidden="true">
          <rect x="1" y="1" width="22" height="16" rx="2.5" fill="none" stroke="currentColor" stroke-width="1.7"/>
          <path d="M4 1h3v9H4zm4.5 0h3v9h-3zm9 0h3v9h-3z"/>
          <path d="M5.5 9v8M10 9v8M14.5 1v16M19 9v8" stroke="currentColor"/>
        </svg>Play the flute
        <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="M3 8h10M8 3l5 5-5 5"/>
        </svg>
      </a>`);
    }
    save('index.html',web?shareHead(html):html);
  }else save(file.fileName,bytes);
  if(file.type==='chunk') js=String(bytes);
  if(file.fileName.endsWith('.css')) css=String(bytes);
}
for(const [key,contents] of Object.entries(raw))save(key,contents);
for(const [gas,binding] of Object.entries(bindings)) save(gas+'/take.json',JSON.stringify(binding));
save('franken_threed-LICENSE.txt',readFileSync(resolve(root,'../../../franken_threed/LICENSE')));
for(const pkg of ['three','@fontsource-variable/inter','@fontsource-variable/fraunces'])
  save(pkg.split('/').at(-1)+'-LICENSE.txt',readFileSync(resolve(root,'node_modules',pkg,'LICENSE')));
if(!js||!css||!html)throw Error('Incomplete build');
if(web){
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
