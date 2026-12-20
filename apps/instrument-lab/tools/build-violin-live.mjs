// Produce one self-contained page. No audio samples, CDN or local server needed.
import fs from 'node:fs'
import {fileURLToPath} from 'node:url'
import {resolve} from 'node:path'
const root=fileURLToPath(new URL('../',import.meta.url))
const read=path=>fs.readFileSync(resolve(root,path),'utf8')
const [out,wasmPath,dataPath]=process.argv.slice(2)
const geo=process.env.VIOLIN_GEOMETRY||resolve(root,'../../data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026')
const table=part=>read(resolve(geo,'top-plate-'+part+'.tsv')).trim().split('\n').slice(2).map(l=>l.split('\t').map(Number))
const rows=table('outline')
const path=[...rows.map(([z,l])=>[z,l]),...rows.reverse().map(([z,,r])=>[z,r])]
const holes=table('fholes').map(([,z,l,r])=>'M'+z+' '+l+'V'+r).join('')
const bytes=fs.readFileSync(wasmPath)
const mod=new WebAssembly.Module(bytes)
if(WebAssembly.Module.imports(mod).length)throw Error('Expected a self-contained WASM module')
const v=new WebAssembly.Instance(mod).exports
for(const name of ['note','melody','controls','card','buffer','render','init','musician','bowed','pose','bones'])if(!v[name])throw Error('Missing '+name)
const data=fs.readFileSync(dataPath)
const header=8*(40+178*10)
const length=(data.length-header)/64
const keep=48000
if(length<keep||!Number.isInteger(length))throw Error('Expected 8 x 2 complete acoustic paths')
const card=new Float64Array(data.buffer,data.byteOffset,header/8)
if(!card.every(Number.isFinite)){
  throw Error('Non-finite violin coefficients')
}
// The normal port assumes at least one transverse sample between
// contacts. Both propagation queues have eight slots per direction.
for(let i=0;i<40;i+=10){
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
// Show the actual rest pose even before the first audio gesture.
new Uint8Array(v.memory.buffer,v.card(),header).set(data.subarray(0,header))
v.init()
const vars={
  BONES:JSON.stringify([...new Float64Array(v.memory.buffer,v.bones(),12)]),
  REST:JSON.stringify([...new Float32Array(v.memory.buffer,v.pose(),48)]),
  STYLE:read('src/violinLive.css'), PLAYER:read('src/violinLive.js'),
  WORKLET:read('src/violin.worklet.js'), RIM:'M'+path.join('L')+'Z',HOLES:holes,
  WASM:bytes.toString('base64'), MODEL:Buffer.concat([data.subarray(0,header),...kernels]).toString('base64'),
  STUDIO:(process.env.VIOLIN_STUDIO||'https://frankensim.org/violin/')
    .replaceAll('&','&amp;').replaceAll('"','&quot;')
}
fs.writeFileSync(out,html.replace(/@@([A-Z]+)@@/g,(_,key)=>{
  if(!vars[key])throw Error(key)
  return vars[key]
}),{flag:'wx'})
console.log(out,fs.statSync(out).size)
