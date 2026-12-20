// Produce one self-contained page. No audio samples, CDN or local server needed.
import fs from 'node:fs'
import {fileURLToPath} from 'node:url'
import {resolve} from 'node:path'
import {gzipSync} from 'node:zlib'
import {build} from 'vite'
const root=fileURLToPath(new URL('../',import.meta.url))
const read=path=>fs.readFileSync(resolve(root,path),'utf8')
const [out,wasmPath,dataPath]=process.argv.slice(2)
const bytes=fs.readFileSync(wasmPath)
const mod=new WebAssembly.Module(bytes)
if(WebAssembly.Module.imports(mod).length)throw Error('Expected a self-contained WASM module')
const v=new WebAssembly.Instance(mod).exports
for(const name of ['note','melody','controls','card','buffer','render','init','musician','bowed','landed','pose','bones'])if(!v[name])throw Error('Missing '+name)
const data=fs.readFileSync(dataPath)
const header=8*(40+178*10)
const length=(data.length-header)/64
const keep=48000
if(length<keep||!Number.isInteger(length))throw Error('Expected 8 x 2 complete acoustic paths')
const card=new Float64Array(data.buffer,data.byteOffset,header/8)
if(!card.every(Number.isFinite)){
  throw Error('Non-finite violin coefficients')
}
// The shell recurrence divides by both angular frequency and loss.
// A zero in either field would otherwise ship a page that fails on play.
for(let i=40;i<card.length;i+=10){
  if(card[i]<=0||card[i+1]<=0)throw Error('Invalid frequency or loss in violin mode '+(i-40)/10)
}
// The normal port assumes at least one transverse sample between
// contacts. Both propagation queues have eight slots per direction.
for(let i=0;i<40;i+=10){
  if(card[i]<=0||card[i+1]<=0||card[i+2]<=0||card[i+3]<0||
     card[i+7]<=0||card[i+8]<=0||card[i+9]<=0){
    throw Error('Invalid propagation coefficients on string '+i/10)
  }
  const half=.005/Math.sqrt(3)
  const across=2*half*96000*Math.sqrt(card[i+2]/card[i+1])
  const twist=card[i]*card[i+7]/96000
  if(!(across>=1&&across<9&&half/twist>0&&half/twist<9&&
       half+twist<=Math.min(.042,card[i+6]))){
    throw Error('Unresolved ribbon transit on string '+i/10)
  }
}
const kernels=[]
for(let k=0;k<16;k++){
  const h=new Float32Array(data.buffer,data.byteOffset+header+4*k*length,length)
  let total=0,omitted=0
  for(let i=0;i<h.length;i++){
    const e=h[i]*h[i]
    total+=e
    if(i>=keep)omitted+=e
  }
  if(!Number.isFinite(total))throw Error('Non-finite acoustic path '+k)
  if(!(omitted/total<0.000003))throw Error('Unresolved acoustic tail')
  kernels.push(Buffer.from(h.buffer,h.byteOffset,keep*4))
}
const html=read('violin-live.html')
// Keep the player portable. Decode the stage only on demand, outside
// the audio worklet. All 3D meshes come from the studio assembly.
const stage=await build({root,configFile:false,publicDir:false,logLevel:'warn',
  build:{write:false,lib:{entry:resolve(root,'src/violinStage.ts'),formats:['es']},
    rollupOptions:{output:{codeSplitting:false}}}})
const output=(Array.isArray(stage)?stage[0]:stage).output
const [chunk]=output
if(output.length!==1||chunk.type!=='chunk'||!chunk.exports.includes('start')||
  !Object.keys(chunk.modules).some(k=>k.endsWith('/franken_threed/tools/ingest/three_renderer.mjs')))
  throw Error('Expected the self-contained FrankenThreeD stage')
// Concert geometry in metres from cello_shell.setup and violin_fields.
// The acoustic card supplies the four bow stations and speaking lengths.
const setup={
  bridge:[[-.01701,-.051375,-.106262937],[-.00526,-.054375,-.106262937],
    [.00599,-.053125,-.106262937],[.01724,-.049375,-.106262937]],
  nut:[[-.00393,-.00935,.214],[.00195,-.00864,.2219],[.00759,-.00805,.2221],[.01254,-.00685,.2219]],
  station:[card[6],card[16],card[26],card[36]],hair:.010,radii:[.00040275,.000399,.0003405,.000132],
  sleeve:{string:0,distance:.034,mass:.00022015405392517934},room:[9.6,14.7,6.2],source:[4.3,4.7,1.48]
}
for(const [i,nut] of setup.nut.entries()){
  if(Math.abs(Math.hypot(...nut.map((x,j)=>x-setup.bridge[i][j]))-card[10*i])>1e-7)
    throw Error('Speaking length does not match Concert string '+i)
}
// Show the actual rest pose even before the first audio gesture.
new Uint8Array(v.memory.buffer,v.card(),header).set(data.subarray(0,header))
v.init()
const vars={
  STAGE:gzipSync(chunk.code).toString('base64'),SETUP:JSON.stringify(setup),
  LENGTHS:JSON.stringify([card[0],card[10],card[20],card[30]]),
  BONES:JSON.stringify([...new Float64Array(v.memory.buffer,v.bones(),12)]),
  REST:JSON.stringify([...new Float32Array(v.memory.buffer,v.pose(),48)]),
  STYLE:read('src/violinLive.css'), PLAYER:read('src/violinLive.js'),
  WORKLET:read('src/violin.worklet.js'),
  BODY:fs.readFileSync(resolve(root,'src/violinBody.webp')).toString('base64'),
  WASM:bytes.toString('base64'), MODEL:Buffer.concat([data.subarray(0,header),...kernels]).toString('base64'),
  STUDIO:(process.env.VIOLIN_STUDIO||'https://frankensim.org/violin/')
    .replaceAll('&','&amp;').replaceAll('"','&quot;')
}
fs.writeFileSync(out,html.replace(/@@([A-Z]+)@@/g,(_,key)=>{
  if(!vars[key])throw Error(key)
  return vars[key]
}),{flag:'wx'})
console.log(out,fs.statSync(out).size)
