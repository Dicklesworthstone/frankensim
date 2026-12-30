// Produce the playable violin, with no audio samples or CDN. index.html is the
// hosted page and keeps its 3D code and acoustic paths in files beside it, so
// that it answers before they arrive. Any other name gives one self-contained
// file that needs no server.
import fs from 'node:fs'
import {fileURLToPath} from 'node:url'
import {basename,dirname,resolve} from 'node:path'
import {createHash} from 'node:crypto'
import {shareTags} from '../cloudflare/studios.mjs'
import {gzipSync} from 'node:zlib'
import {build} from 'vite'
const root=fileURLToPath(new URL('../',import.meta.url))
const read=path=>fs.readFileSync(resolve(root,path),'utf8')
const [out,wasmPath,dataPath]=process.argv.slice(2)
const bytes=fs.readFileSync(wasmPath)
const mod=new WebAssembly.Module(bytes)
if(WebAssembly.Module.imports(mod).length)throw Error('Expected a self-contained WASM module')
const v=new WebAssembly.Instance(mod).exports
for(const name of ['note','melody','articulation','ring_down','controls','draw','capacity','card','buffer','render','init','musician','station','bowed','landed','pose','bones','grasp','limbs'])if(!v[name])throw Error('Missing '+name)
const desc=JSON.parse(read('../../data/instruments/descriptions/violin/cannone-live.json'))
const data=fs.readFileSync(dataPath)
const study=fs.existsSync(dataPath+'.json')?JSON.parse(fs.readFileSync(dataPath+'.json','utf8')):null
if(study){
  const scan=read('../../data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026/shell-assembly-h6.tsv')
  const digest=x=>createHash('sha256').update(x).digest('hex')
  if(study.model!==digest(data)||study.graduation?.scan!==digest(scan))
    throw Error('Live shell and acoustic paths differ')
}
const modes=(study?desc.graduated:desc).body_modes
const header=8*(40+modes*10)
const length=(data.length-header)/64
const keep=48000
if(length<keep||!Number.isInteger(length))throw Error('Expected 8 x 2 complete acoustic paths')
const card=new Float64Array(data.buffer,data.byteOffset,header/8)
if(!card.every(Number.isFinite)){
  throw Error('Non-finite violin coefficients')
}
// Drawing and wave ports use the same mounts. The solver owns admission.
const tail=desc.tailpiece,loss=desc.return,band=desc.band
const rows=[4,desc.board_m,desc.nut_spacing_m,desc.clearance_slope,
  tail.length_m,tail.volume_m3,tail.density_kg_m3,desc.max_normal_load_n,
  band.length_m,band.width_m,band.strip_mass_kg,band.density_kg_m3,band.strip_tension_n,
  band.fibres_per_strip,band.young_pa,band.viscosity_pa_s,band.quality,band.modes]
for(let i=0;i<4;i++){
  const mass=desc.sleeve?.string===i?desc.sleeve:null
  rows.push(...card.subarray(10*i,10*i+10),desc.bow_offsets_m[i],desc.afterlength_m,
    mass?.distance??0,mass?.mass??0,loss.tail,loss.nut,loss.pad,loss.spreading)
}
const assembly=new Float64Array([...rows,...card.subarray(40)])
if(assembly.byteLength>v.capacity())throw Error('Assembly exceeds the worklet capacity')
new Float64Array(v.memory.buffer,v.card(),assembly.length).set(assembly)
if(!v.init(assembly.byteLength))throw Error('Invalid or unresolved mechanical assembly')
if(v.articulation(4)!==864||v.articulation(5)!==0||v.articulation(0)!==0||!v.tremolo_rate?.(8))
  throw Error('Rebuild fs-sliding-spans for portato and adjustable bowed tremolo')
const ringFrames=desc.ring_seconds*48000
if(!Number.isInteger(ringFrames)||ringFrames<=3*48000||!v.ring_down(ringFrames))
  throw Error('Invalid free decay budget')
if(!v.let_go||!v.rest_after)throw Error('Rebuild fs-sliding-spans for graded finger release')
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
const hosted=basename(out)==='index.html'
// The digest in the name keeps an open page on the files it was built with.
function beside(name,extension,data){
  const file=name+'-'+createHash('sha256').update(data).digest('hex').slice(0,12)+'.'+extension
  if(hosted){
    const path=resolve(dirname(out),file)
    if(!fs.existsSync(path))fs.writeFileSync(path,data,{flag:'wx'})
    else if(!fs.readFileSync(path).equals(data))throw Error('Mismatched '+file)
  }
  return file
}
// The rest of a script tag: a file to ask for, or the content itself.
const part=(name,extension,data,pack=x=>x)=>hosted?' data-src="'+beside(name,extension,data)+'">'
  :'>'+pack(data).toString('base64')
// Only the hosted build needs the two social previews. Their URLs always
// point at the public route, so a portable HTML file still plays on its own.
const preview=JSON.parse(read('share/violin/live/meta.json'))
for(const [kind,height] of [['opengraph',630],['twitter',600]]){
  const png=fs.readFileSync(resolve(root,'share/violin/live',kind+'-image.png'))
  if(png.readUInt32BE(16)!==1200||png.readUInt32BE(20)!==height)throw Error('Wrong '+kind+' dimensions')
  preview[kind]=beside(kind+'-image','png',png)
}
const html=read('violin-live.html').replace('</title>','</title>\n'+shareTags('violin/live',preview))
// Keep the player portable. Decode the stage only on demand, outside
// the audio worklet. All 3D meshes come from the studio assembly.
const stage=await build({root,configFile:false,publicDir:false,logLevel:'warn',
  build:{write:false,lib:{entry:resolve(root,'src/violinStage.ts'),formats:['es']},
    rollupOptions:{output:{codeSplitting:false}}}})
const output=(Array.isArray(stage)?stage[0]:stage).output
// The renderer switch styles the second surface as well as its control.
// Embed that stylesheet too. A blob import cannot fetch sibling files.
const chunk=output.find(file=>file.type==='chunk')
const style=output.find(file=>file.type==='asset'&&file.fileName.endsWith('.css'))
if(output.length!==2||!chunk||!style||!chunk.exports.includes('start')||
  !Object.keys(chunk.modules).some(k=>k.endsWith('/franken_threed/tools/ingest/three_renderer.mjs')))
  throw Error('Expected the self-contained FrankenThreeD stage')
// The page is one classic script. Carry the shared modules beside it.
async function shared(entry,name){
  const made=await build({root,configFile:false,publicDir:false,logLevel:'warn',
    build:{write:false,lib:{entry:resolve(root,'src',entry),formats:['iife'],name}}})
  const {code}=(Array.isArray(made)?made[0]:made).output[0]
  if(code.includes('</script'))throw Error(entry+' would close its own script tag')
  return code
}
const modules=await shared('violinMidi.ts','violinMidi')+await shared('insist.ts','line')
// Concert geometry in metres from cello_shell.setup and violin_fields.
// The acoustic card supplies the four bow stations and speaking lengths.
const setup={
  bridge:desc.bridge,nut:desc.nut,cardBytes:assembly.byteLength,ringFrames,
  station:[card[6],card[16],card[26],card[36]],hair:band.width_m,radii:desc.radii,
  sleeve:desc.sleeve,room:[9.6,14.7,6.2],source:[4.3,4.7,1.48],graduation:study?.graduation
}
// A curved middle phalanx bears on the stick. Use the same adult hand,
// posture and thumb supports as the offline finger solver.
const hold=desc.hold
setup.suspension=[hold.bounce.inertia_kg_m2,hold.bounce.lift_m,hold.bounce.return_s,
  hold.mass_kg,hold.bounce.midspan_n_m,hold.bounce.held_q]
setup.crossing=[hold.sweep_speed_mps,hold.wrist_extension_m]
const digits=JSON.parse(read('../../data/anatomy/human/press.json'))
const posture=read('../../data/instruments/descriptions/players/cello-hand.tsv')
  .trim().split('\n').filter(s=>s&&!s.startsWith('#')).map(s=>s.split(/\s+/).slice(1).map(Number))
const rad=x=>x*Math.PI/180
const contact=posture.map((r,i)=>[digits[i][1]*.001*r[3],digits[i][8]*.001*r[4],
  hold.cane_height_m[i]-.00054,hold.cane_radius_m[i],rad(hold.bearing_degrees[i])])
// A zero station and offset select the distal pad on the common hand.
contact[3][0]=contact[3][1]=0
const grasp=contact.map(([s,h,,,a],i)=>{
  if(!s&&!h)return hold.little_span_drop_m
  const base=rad(hold.base_degrees[i]),length=digits[i][0]*.001
  return [length*Math.cos(base)+s*Math.cos(a)-h*Math.sin(a),
    length*Math.sin(base)+s*Math.sin(a)+h*Math.cos(a)]
})
const points=setup.bridge.map((b,i)=>b.map((x,j)=>x+(setup.nut[i][j]-x)*setup.station[i]/card[10*i]))
const [a,b,c]=points.slice(1).map((p,i)=>Math.atan2(p[1]-points[i][1],p[0]-points[i][0]))
setup.grip=[hold.mass_kg*9.80665*Math.cos(rad(hold.tilt_degrees)),
  hold.balance_m-hold.heel_m-hold.thumb_m,hold.thumb_m,hold.moment_limit_nm,
  hold.thumb_rest_n,hold.opposition,(3*a-b)/2,(a+b)/2,(b+c)/2,(3*c-b)/2,
  ...grasp.flatMap((pair,i)=>[...pair,...contact[i].slice(0,2),hold.sites_m[i]-hold.thumb_m,hold.preload_n[i]]),
  ...hold.support_m.flat()]
const bones=[...new Float64Array(v.memory.buffer,v.bones(),12)]
const centre=points=>[0,2,1].map(i=>points.reduce((s,p)=>s+p[i],0)/(i===1?-4:4))
const origin=centre(desc.nut)
const [,dy,dz]=centre(desc.bridge).map((v,i)=>v-origin[i])
const span=Math.hypot(dy,dz)
const basis=[[1,0,0],[0,dy/span,dz/span],[0,dz/span,-dy/span]]
setup.hand={nut:desc.nut,bridge:desc.bridge,radii:desc.radii,fingerTensions:true,
  board:desc.board_m,spacing:desc.nut_spacing_m,slope:desc.clearance_slope,
  wires:[0,10,20,30].map(i=>({length:card[i]})),
  posture:{origin,basis,knuckles:posture.map(r=>r.slice(0,3)),
    grasp,contact,levers:hold.sites_m,thumbAt:hold.thumb_m,support:hold.support_m,
    bones:digits.map(r=>[r[0],r[1],r[2],r[8]].map(x=>x*.001))}}
new Float64Array(v.memory.buffer,v.card(),setup.grip.length).set(setup.grip)
if(!v.grasp(setup.grip.length*8,1)||!v.anticipate_grip())throw Error('Invalid violin grip')
if(!v.recruit?.())throw Error('Rebuild fs-sliding-spans for the four stopping tendons')
if(!v.crossing_speed?.(...setup.crossing))throw Error('Invalid wrist sweep or outdated motor')
if(!v.suspension?.(...setup.suspension)||v.articulation(6)!==0||v.articulation(0)!==0)
  throw Error('Rebuild fs-sliding-spans or check the pivot inertia and return gesture')
v.musician(1)
setup.limbs=[...new Float32Array(v.memory.buffer,v.limbs(),84)]
for(const [i,nut] of setup.nut.entries()){
  if(Math.abs(Math.hypot(...nut.map((x,j)=>x-setup.bridge[i][j]))-card[10*i])>1e-7)
    throw Error('Speaking length does not match Concert string '+i)
}
// Show the actual rest pose even before the first audio gesture.
const vars={
  MODES:modes,
  ORIGIN:study?'Il Cannone · lighter plates':'Guarneri del Gesù, 1743',
  PLATES:study?'This study keeps the outline of Guarneri’s 1743 Il Cannone. It uses the wood densities and plate thickness ranges reported for the 1704 Betts Stradivari. The shape of each thickness zone follows the Guarneri scan. '+
    (study.seated?'The body vibrates against two yielding supports, estimates of the player’s jaw and shoulder. ':''):'',
  STAGE:part('stage','js',Buffer.from(chunk.code),gzipSync),SETUP:JSON.stringify(setup),
  LENGTHS:JSON.stringify([card[0],card[10],card[20],card[30]]),
  BONES:JSON.stringify(bones),
  REST:JSON.stringify([...new Float32Array(v.memory.buffer,v.pose(),48)]),
  STYLE:read('src/violinLive.css')+read('src/violinInsets.css')+Buffer.from(style.source).toString('utf8'),
  PLAYER:read('src/violinLive.js'),
  WORKLET:read('src/violin.worklet.js'), MODULES:modules,
  BODY:fs.readFileSync(resolve(root,'src/violinBody.webp')).toString('base64'),
  WASM:bytes.toString('base64'), MODEL:part('model','bin',Buffer.concat([Buffer.from(assembly.buffer),...kernels])),
  STUDIO:(process.env.VIOLIN_STUDIO||'https://frankensim.org/violin/')
    .replaceAll('&','&amp;').replaceAll('"','&quot;')
}
fs.writeFileSync(out,html.replace(/@@([A-Z]+)@@/g,(_,key)=>{
  if(vars[key]==null||(!vars[key]&&key!=='PLATES'))throw Error(key)
  return vars[key]
}),{flag:'wx'})
console.log(out,fs.statSync(out).size)
