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
for(const name of ['note','controls','card','buffer','render','init'])if(!v[name])throw Error('Missing '+name)
const data=fs.readFileSync(dataPath)
const header=8*(40+178*6)
const length=(data.length-header)/32
const keep=48000
if(length<keep||!Number.isInteger(length))throw Error('Expected 4 x 2 complete acoustic paths')
const kernels=[]
for(let k=0;k<8;k++){
  const h=new Float32Array(data.buffer,data.byteOffset+header+4*k*length,length)
  let total=0,omitted=0
  for(let i=0;i<h.length;i++){
    const e=h[i]*h[i]
    total+=e
    if(i>=keep)omitted+=e
  }
  if(!(omitted/total<0.000003))throw Error('Unresolved acoustic tail')
  kernels.push(Buffer.from(h.buffer,h.byteOffset,keep*4))
}
const html=read('violin-live.html')
const vars={
  STYLE:read('src/violinLive.css'), PLAYER:read('src/violinLive.js'),
  WORKLET:read('src/violin.worklet.js'), RIM:'M'+path.join('L')+'Z',HOLES:holes,
  WASM:bytes.toString('base64'), MODEL:Buffer.concat([data.subarray(0,header),...kernels]).toString('base64'),
  STUDIO:process.env.VIOLIN_STUDIO||'https://frankensim.org/violin/'
}
fs.writeFileSync(out,html.replace(/@@([A-Z]+)@@/g,(_,key)=>{
  if(!vars[key])throw Error(key)
  return vars[key]
}),{flag:'wx'})
console.log(out,fs.statSync(out).size)
