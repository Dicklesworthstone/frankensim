import type {Geometry, Probe, stage} from './dudukStage'
import type {Fingering} from './dudukMidi'
import {breathView,lipSection} from './dudukBreath'
import {Spectrum,windowSize,strongestBand,pressureBands,pressureBars,projectColumn} from './dudukSpectrum'
import Unpacker from './dudukPageWorker.ts?worker&inline'
import {asking} from './askWorker'
export const rate=48000
// Corresponds to profile::player::OBSERVATIONS in fs-wind-live.
export const jointsWidth=140
const playerOffset=2172188
export type Line={notes:[number,number][],title:string,end:number}
export type Take={instrument:string,score:Line[],geometry:Geometry,grip:number[][],edge:number,shade:number,shadeC:number,vocal:number[],refills:number[],seconds:number,pages:string[],contacts:number[],releases:number[],fingerContacts:number[][],tongueContacts:[number,number][],playerWidth:number,audio:Record<string,string>,chart:Record<number,Fingering>,scoreHash:string}
export const el=<T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as T
export const time=(t:number)=>Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0')
export const label=(n:number)=>['C','C♯','D','D♯','E','F','F♯','G','G♯','A','B♭','B'][n%12]+String(Math.floor(n/12)-1)
const gold='#ffcd88',mint='#87ddce',thin='#bdd6cf28'
type C=CanvasRenderingContext2D
export async function get(url:string,sha?:string,signal?:AbortSignal){
  const res=await fetch(url,{signal})
  if(!res.ok)throw Error('Missing '+url)
  const bytes=await res.arrayBuffer()
  if(sha)await verify(bytes,sha,url)
  return bytes
}
async function verify(bytes:ArrayBuffer,sha:string,url:string){
  const actual=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),x=>x.toString(16).padStart(2,'0')).join('')
  if(actual!==sha)throw Error('Digest mismatch · '+url)
}
let unpack:((file:ArrayBuffer,handOver:Transferable[])=>Promise<ArrayBuffer>)|undefined
/** A page of the solve's own numbers. Its digest is checked once it is unpacked. */
async function getPage(url:string,sha:string,signal:AbortSignal){
  const file=await get(url,undefined,signal)
  unpack??=asking<ArrayBuffer,ArrayBuffer>(new Unpacker())
  const page=await unpack(file,[file])
  await verify(page,sha,url)
  return page
}

export class Pages{
  cache=new Map<number,ArrayBuffer>()
  hasWindow(end:number,count=windowSize){
    const start=Math.max(0,end-count+1)
    // Both the readout and the plot must wait for both sides of a page break.
    return end<this.take.seconds*rate&&this.cache.has(Math.floor(end/96000))&&
      this.cache.has(Math.floor(start/96000))
  }
  readonly spectrum=new Spectrum(end=>this.hasWindow(end)?this.history(end,windowSize,2):undefined)
  active=new Map<number,Promise<void>>()
  private requests=new Map<number,AbortController>()
  private anchor=0
  revision=0
  constructor(readonly path:string,readonly take:Take){}
  focus(index:number){
    this.anchor=index
    for(const [i,controller] of this.requests){
      if(Math.abs(i-index)>1){
        controller.abort();this.requests.delete(i);this.active.delete(i)
      }
    }
  }
  load(i:number):Promise<void>{
    if(i<0||i>=this.take.pages.length||this.cache.has(i))return Promise.resolve()
    const running=this.active.get(i)
    if(running)return running
    const controller=new AbortController()
    this.requests.set(i,controller)
    const work=getPage(this.path+i+'.pack',this.take.pages[i]!,controller.signal).then(data=>{
      if(controller.signal.aborted)return
      if(data.byteLength!==playerOffset+jointsWidth*(4+2*1000))throw Error('Invalid probe page')
      this.cache.set(i,data)
      this.revision++
      if(this.cache.size>6){
        const far=[...this.cache.keys()].sort((a,b)=>Math.abs(b-this.anchor)-Math.abs(a-this.anchor))[0]!
        this.cache.delete(far)
      }
    }).catch(error=>{
      if(!controller.signal.aborted)throw Error('Couldn’t load pressure samples at '+time(i*2),{cause:error})
    }).finally(()=>{
      if(this.requests.get(i)===controller){this.active.delete(i);this.requests.delete(i)}
    })
    this.active.set(i,work)
    return work
  }
  probe(t:number):Probe|undefined{
    const a=this.cache.get(Math.floor(t/96000))
    if(!a)return
    const n=t%96000
    const s=new Float32Array(a,0,6),q=new Int16Array(a,768024+n*12,6)
    // Each multi-rate channel carries its own full scale. A player tick
    // spans 96 samples, while the airway spans 48 and the tip just one.
    const lips=new Int16Array(a,playerOffset+jointsWidth*(4+2*Math.floor(n/96)),jointsWidth)
    const throat=new Int16Array(a,2008188+82*Math.floor(n/48),41)
    return {tip:s.map((k,i)=>k*q[i]!),row:new Float32Array(a,24+384*Math.floor(n/48),96),
      player:new Float32Array(a,playerOffset,jointsWidth).map((k,i)=>k*lips[i]!),
      oral:new Float32Array(a,2008024,41).map((k,i)=>k*throat[i]!)}
  }
  history(t:number,count:number,channel:number){
    const data=new Float32Array(count)
    for(let i=0;i<count;){
      const sample=t-count+i+1
      if(sample<0){i++;continue}
      const k=sample%96000,size=Math.min(count-i,96000-k),a=this.cache.get(Math.floor(sample/96000))
      if(a){
        const scale=new Float32Array(a,0,6)[channel]!,q=new Int16Array(a,768024+k*12,size*6)
        for(let j=0;j<size;j++)data[i+j]=q[j*6+channel]!*scale
      }
      i+=size
    }
    return data
  }
  field(t:number){
    // The map stays 2.4 m wide in portrait, so its corners can be
    // further than seven milliseconds from a vent in expanded view.
    const canvas=el('ink')
    const reach=Math.hypot(1.2+this.take.geometry[10]![0]/2,1.272*canvas.clientHeight/Math.max(1,canvas.clientWidth)+.011)
    const frames=2+Math.floor(reach/.3432)
    if(!this.hasWindow(t,frames*48))return new Float32Array(0)
    const data=new Float32Array(11*frames)
    for(let j=0;j<frames;j++){
      const ms=Math.floor(t/48)-j,b=this.cache.get(Math.floor(ms/2000))
      if(b)data.set(new Float32Array(b,1920024+(ms%2000)*44,11),11*j)
    }
    return data
  }
}

function pen(id:string):[C,number,number]{
  const canvas=el<HTMLCanvasElement>(id),w=canvas.clientWidth,h=canvas.clientHeight,k=Math.min(2,devicePixelRatio)
  if(canvas.width!==Math.round(w*k)||canvas.height!==Math.round(h*k)){
    canvas.width=Math.round(w*k);canvas.height=Math.round(h*k)
  }
  const c=canvas.getContext('2d')!
  c.setTransform(k,0,0,k,0,0);c.clearRect(0,0,w,h)
  c.lineWidth=1;c.font='11px "JetBrains Mono", monospace';c.textBaseline='middle';c.textAlign='left'
  return [c,w,h]
}
export function spectrumView(scope:Spectrum,now:number,samples?:Float32Array){
  const [c,w,h]=pen('ink'),peak=samples&&strongestBand(pressureBands(samples))
  el('peak').textContent=peak?peak.hz.toFixed(1)+' Hz · '+peak.pa.toFixed(peak.pa<10?1:0)+' Pa':
    samples?'Quiet':'Loading…'
  scope.draw(c,w,h,now,peak)
}
function line(c:C,x:number,y:number,u:number,v:number,color:string){
  c.strokeStyle=color;c.beginPath();c.moveTo(x,y);c.lineTo(u,v);c.stroke()
}
function dot(c:C,x:number,y:number,r:number,color:string){
  c.fillStyle=color;c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.fill()
}

export function strip(data:Take,frame:number,cue:number){
  const [c,w,h]=pen('roll'),s=w/data.seconds
  for(let i=0;i<data.seconds;i+=10)line(c,i*s,0,i*s,h,i%60===0?'#b0d3cb45':'#b0d3cb13')
  const now=frame/rate
  for(const [j,phrase] of data.score.entries()){
    const from=phrase.notes[0]![0]
    if(j===cue){c.fillStyle='#ffcd8815';c.fillRect(from*s,0,(phrase.end-from)*s,h)}
    phrase.notes.forEach(([t,num],i)=>{
      const end=phrase.notes[i+1]?.[0]??phrase.end
      c.fillStyle=t<=now&&now<end?'#fff6d1':t<now?gold:mint+'b5'
      c.fillRect(t*s,(h-6)*(70-num)/20,Math.max(1.1,(end-t)*s-.8),3)
    })
  }
  for(const t of data.refills)line(c,t*s,h*.72,t*s,h*.87,thin)
  if(w>750){c.fillStyle='#a8bfbe';c.textAlign='center';c.fillText('Circular breath',285*s,15)}
  c.lineWidth=1.8;line(c,now*s,0,now*s,h,gold);dot(c,now*s,3,3,gold)
}

function drawGap(gap:number,flow:number,contact:number){
  const [c,w,h]=pen('detail')
  const half=Math.max(0,gap)*h/2050
  c.translate(0,h/2)
  for(const side of [-1,1]){
    c.save();c.scale(1,side)
    const g=c.createLinearGradient(0,0,0,h*.53)
    g.addColorStop(0,contact?'#ff8942':gold);g.addColorStop(1,'#80502c')
    c.fillStyle=g;c.beginPath()
    c.moveTo(.19*w,half);c.bezierCurveTo(.45*w,half,.57*w,h*.25,w,.29*h)
    c.lineTo(w,.47*h);c.bezierCurveTo(.57*w,h*.44,.45*w,half+6,.19*w,half+3)
    c.closePath();c.fill()
    for(let i=1;i<4;i++){
      c.strokeStyle='#43281665';c.beginPath();c.moveTo(.19*w,half+i)
      c.bezierCurveTo(.45*w,half+2*i,.58*w,h*(.25+i*.045),w,(.29+i*.04)*h);c.stroke()
    }
    c.restore()
  }
  if(contact)dot(c,.19*w,0,3.5,'#ff8963')
  if(Math.abs(flow)>.5){
    const end=w*(.24+Math.min(.67,Math.abs(flow)*.004))
    c.lineWidth=1.6;line(c,6,0,end,0,mint)
    const x=flow>0?end:6
    for(const y of [-4,4])line(c,x,0,x-Math.sign(flow)*6,y,mint)
  }
}

export function panel(probe:Probe,history:Float32Array,gaps:Float32Array){
  const {row:r,tip}=probe
  el('beat').textContent=tip[4]!>0?'Contact':r[0]!>10?'Open':'Rest'
  el('gap').textContent=tip[0]!.toFixed(1)
  el('jet').textContent=tip[3]!.toFixed(1)
  el('pressure').textContent=tip[2]!.toFixed(0)+' Pa'
  el('breath').textContent=r[0]!.toFixed(0)+' Pa'
  el('meter').style.width=Math.min(100,r[0]!/50)+'%'
  for(let i=0;i<10;i++){
    const finger=el('fingers').children[i] as HTMLElement
    finger.style.backgroundColor='rgba(135,221,206,'+(1-r[11+i]!)+')'
    finger.title='Hole '+(i+1)+' · '+Math.round(100*r[11+i]!)+'% lift'
  }
  drawGap(tip[0]!,tip[3]!,tip[4]!)
  const [c,w,h]=pen('trace')
  if(!gaps.length){
    c.fillStyle=gold;c.fillText('Loading…',0,h/2)
    return
  }
  for(let i=0;i<=8;i++)line(c,i*w/8,0,i*w/8,h,thin)
  line(c,0,h/2,w,h/2,thin)
  const plot=(v:Float32Array,color:string,scale:number,center:number)=>{
    c.strokeStyle=color;c.lineWidth=1.5;c.beginPath()
    for(let i=0;i<v.length;i++)c.lineTo(w*i/v.length,h*(.5-(v[i]!-center)/scale))
    c.stroke()
  }
  plot(gaps,mint+'aa',620,150);plot(history,gold,6400,0)
}

type Studio=Awaited<ReturnType<typeof stage>>
function anatomyLabels(c:C,w:number,h:number,top:number,p:Float32Array,scene:NonNullable<Studio>){
  const left=scene.project(10,-156,-69),right=scene.project(10,-156,69)
  const mark=(at:typeof left,text:string,f:number,end:boolean,color=mint)=>{
    if(!at.front||at.x<0||at.x>w||at.y<0||at.y>h)return
    const width=c.measureText(text).width+12,x=end?w-width-9:9
    const y=top+17+(h-top-(w<550?46:56))*f
    line(c,end?x:x+width,y,at.x,at.y,color+'b0')
    dot(c,at.x,at.y,2.5,color)
    c.fillStyle='#0e181beb';c.beginPath();c.roundRect(x,y-10,width,20,4);c.fill()
    c.fillStyle=color;c.fillText(text,x+6,y)
  }
  const side=scene.lipSide()
  if(side){
    mark(scene.project(-24,1,side*(49+p[92]!/2.4)),p[92]!.toFixed(1)+' mL',.46,side<0)
    mark(scene.project(11,5,side*7),p[90]!.toFixed(2)+' N',.13,side>0)
    mark(scene.project(10,-6,side*7),p[82]!.toFixed(2)+' N',.86,side>0)
    return
  }
  const tip=scene.oralTip()
  if(tip!==undefined){
    const load=p[91]!
    mark(scene.project(tip,-.4-p[128]!,0),load>0?'Tip contact':'Tongue tip',.64,true,load>0?gold:mint)
    mark(scene.project(-73,5,-1),p[94]!>.9999?'Sealed':'Back of tongue',.43,false)
    mark(scene.project(-28,-38,0),'Jaw',.9,false)
    if(w>500){
      mark(scene.project(-9,6,-2),'Upper teeth',.07,false)
      mark(scene.project(4,5,0),'Upper lip',.03,true)
      mark(scene.project(4,-4,0),'Lower lip',.9,true)
      mark(scene.project(27,3,-.5),'Blades',.35,true,gold)
    }
    return
  }
  if(w>550){
    mark(scene.project(7,-57,0),'Trachea',.04,false)
    mark(scene.project(17,-130,-34),'Bronchi',.17,true)
  }
  mark(left,'Left '+p[134]!.toFixed(2)+' L',.51,left.x>right.x)
  mark(right,'Right '+p[135]!.toFixed(2)+' L',.38,left.x<=right.x)
  const mm=p[136]!
  const edge=scene.diaphragm()
  if(edge)mark(edge,'Diaphragm '+Math.abs(mm).toFixed(1)+' mm '+(mm>=0?'below':'above')+' rest',.97,w<550,gold)
}
export function breathPanel(probe:Probe,take:Take,scene:Studio,labels:boolean){
  const p=probe.player
  const [c,w,h]=pen('ink')
  const [s,u,v]=pen('seal')
  if(!p){
    c.fillStyle=gold;c.textAlign='center';c.fillText('Play a note to start breathing',w/2,h/2)
    return
  }
  const title=el('headline')
  const top=title.offsetTop+title.offsetHeight
  if(!scene)breathView(c,w,h,top,probe,take.vocal)
  else if(labels)anatomyLabels(c,w,h,top,p,scene)
  lipSection(s,u,v,probe)
  el('upper').textContent=p[90]!.toFixed(2)
  el('lower').textContent=p[82]!.toFixed(2)
  el('pocket').textContent=p[92]!.toFixed(1)+' mL'
  el('volume').style.width=100*p[92]!/40.8+'%'
  el('activity').textContent=p[93]!<0?'Into cheeks':'From cheeks'
  el('discharge').textContent=Math.abs(p[93]!).toFixed(0)+' mL/s'
  el('palate').textContent=p[95]!.toFixed(0)+' mL/s'
  el('nostrils').textContent=p[96]!.toFixed(0)+' mL/s'
  el('opening').textContent=probe.tip[0]!.toFixed(0)+' µm'
  const load=p[91]!,clearance=p[128]!
  el('tipState').textContent=load>0?'Tongue force':'Tongue gap'
  el('tipValue').textContent=load>0?(load<.0001?'<0.1':(1000*load).toFixed(1))+' mN':
    (clearance>0&&clearance<.01?'<0.01':clearance.toFixed(2))+' mm'
  el('lungVolume').textContent=(p[134]!+p[135]!).toFixed(2)+' L'
  el('airway').textContent=p[139]!>p[138]!+1?'Low on air. The lungs can supply '+Math.round(p[138]!)+' of the requested '+Math.round(p[139]!)+' Pa.':
    load>0?'The tip bears on the reed while pressure builds. Watch the opening as it lets go.':
    p[133]!>0?'The tongue is moving toward the blade. No force passes across the gap.':
    p[129]!>.4?'The tongue pulls clear. Air passes between the blades.':
    p[94]!>.9999?'The back of the tongue seals the mouth. The cheeks take over the air supply.':
    Math.round(p[96]!)>0?'The player takes a breath between phrases.':p[94]!>0?'The tongue narrows the passage to the mouth.':
    probe.row[0]!>0?'Breath crosses the glottis and passes between the blades.':'At rest. The two blades part as lip pressure eases.'
}
export const views:Record<string,[string,string]>={
 portrait:['The low E body','Drag to rotate · scroll to zoom · shift-drag to pan'],
 hands:['Touch and release','Tap a finger to inspect it · drag to rotate'],
 breathing:['From breath to sound','Schematic · amber above blowing pressure, teal below · mouth motion enlarged'],
 reed:['Ghamish','12× tip motion · orange marks contact · turquoise marks the jet'],
 bore:['The standing wave','Amber compresses · turquoise rarefies · 32 bore stations'],
 air:['Sound leaving the vents','Direct pressure in the bore plane · 350 Hz low-pass · 2.4 m across'],
 power:['Where the breath goes','Work per second at the inlet and reed · losses in turquoise'],
 modes:['Pressure along the bore','Tap an order to compare with an ideal tube'],
 spectrum:['Inside the note','Inlet pressure · 42.7 ms Hann window · 0 to 2 kHz']
}
function column(c:C,w:number,h:number,p:Float32Array){
  const coeff=projectColumn(p),k=el<HTMLSelectElement>('order').selectedIndex
  const order=2*k+1,amplitude=coeff[k]!
  const limit=Number(el<HTMLSelectElement>('rangePa').value)
  el('coefficient').textContent=amplitude.toFixed(1)+' Pa'
  const left=48,right=w-18,top=w>480?110:96,bottom=h*.61,mid=(top+bottom)/2
  const x=(u:number)=>left+(right-left)*u
  const y=(pa:number)=>mid-pa*(bottom-top)/(2*limit)
  c.fillStyle=mint;c.fillText('● Bore',left,top-17)
  c.fillStyle=gold;c.fillText('━ Order '+order,left+78,top-17)
  c.textAlign='right'
  if(Math.abs(amplitude)>limit||p.some(v=>Math.abs(v)>limit)){
    c.fillStyle='#ff996b';c.fillText('Off scale',right,top-17)
  }
  for(const pa of [limit,0,-limit]){
    line(c,left,y(pa),right,y(pa),pa===0?'#c8e4e956':thin)
    c.fillStyle='#c5d0d0';c.fillText(pa===0?'0 Pa':String(pa),left-6,y(pa))
  }
  c.fillText('Foot',right,bottom+14);c.textAlign='left';c.fillText('Reed',left,bottom+14)
  c.save();c.beginPath();c.rect(left-3,top-3,right-left+6,bottom-top+6);c.clip()
  for(let i=1;i<order;i+=2){
    const at=x(i/order)
    line(c,at,top,at,bottom,'#ffcd8844');dot(c,at,mid,3,gold)
  }
  c.beginPath()
  for(let i=0;i<32;i++)c.lineTo(x(i/31),y(p[i]!))
  c.strokeStyle=mint;c.stroke()
  for(let i=0;i<32;i++)dot(c,x(i/31),y(p[i]!),2,mint)
  c.beginPath()
  for(let i=0;i<=256;i++)c.lineTo(x(i/256),y(amplitude*Math.cos(order*Math.PI*i/512)))
  c.lineWidth=2;c.strokeStyle=gold;c.stroke();c.restore()
  const stride=(w-24)/8,base=.85*h-9
  c.textAlign='center'
  line(c,12,base,w-12,base,thin)
  coeff.forEach((v,i)=>{
    const at=12+stride*(i+.5)
    if(i===k){
      c.fillStyle='#ffcd8816';c.beginPath()
      c.roundRect(at-.48*stride,h*.70,.96*stride,h*.30-6,7);c.fill()
    }
    c.fillStyle=i===k?gold:'#c5d0d0'
    c.fillText(String(2*i+1),at,h-16)
    if(w>550)c.fillText(Math.round(v)+' Pa',at,h*.70+12)
    c.fillStyle=i===k?gold:v<0?mint:'#b8ced3'
    c.fillRect(at-.31*stride,base,.62*stride,-h*.08*Math.max(-1,Math.min(1,v/limit)))
  })
}

function field(c:C,w:number,h:number,data:Float32Array,shape:Geometry){
  const step=Math.max(4,Math.ceil(w/166))
  for(let y=70;y<h-15;y+=step)for(let x=0;x<w;x+=step){
    let sum=0
    for(let p=0;p<11;p++){
      const [u,,height,bore,az]=shape[p]!
      const dx=(x/w-.5)*2.4-(u-shape[10]![0]/2)
      const dy=(y-h*.53)/w*2.4+(height+bore)*Math.cos(az)
      const r=Math.sqrt(dx*dx+dy*dy)
      const delay=r/.3432,j=Math.floor(delay),f=delay-j
      sum+=((1-f)*data[11*j+p]!+f*data[11*(j+1)+p]!)/Math.max(.02,r)
    }
    c.fillStyle=sum<0?mint:gold;c.globalAlpha=.025+.88*Math.tanh(Math.abs(sum)*14)
    c.fillRect(x,y,step-.4,step-.4)
  }
  c.globalAlpha=1;line(c,w*.5-w*shape[10]![0]/4.8,h*.53,w*.5+w*shape[10]![0]/4.8,h*.53,'#fff4d9')
}
export function overlay(scene:Studio,mode:string,probe:Probe,shape:Geometry,history:Float32Array,
  radiation:Float32Array,labels:boolean,flow:boolean){
  const [c,w,h]=pen('ink'),r=probe.row
  if((mode==='air'&&!radiation.length)||(mode==='spectrum'&&!history.length)){
    c.fillStyle=gold;c.textAlign='center';c.fillText('Loading…',w/2,h/2)
    return
  }
  if(mode==='hands'){
    if(!scene||!labels||!probe.player)return
    const i=el<HTMLSelectElement>('finger').selectedIndex
    const knee=i===9&&shape[10]![0]<.45&&el<HTMLSelectElement>('hand').value==='lever'
    const [axis,,wall,bore]=shape[9]!
    const p=knee?scene.project(axis*1000,0,-1000*(wall+bore)):scene.fingertip(i)
    if(p?.front){
      c.strokeStyle=gold;c.lineWidth=1.7
      c.beginPath();c.arc(p.x,p.y,10,0,2*Math.PI);c.stroke()
      const x=Math.max(53,Math.min(w-53,p.x+(p.x<w*.5?60:-60)))
      const y=Math.min(h-37,Math.max(77,p.y+(i<5?48:-48)))
      line(c,p.x,p.y,x,y,gold)
      c.fillStyle='#10191cef';c.beginPath();c.roundRect(x-46,y-11,92,22,6);c.fill()
      c.fillStyle=gold;c.textAlign='center';c.fillText(knee?'Knee vent':el<HTMLSelectElement>('finger').value,x,y)
    }
    return
  }
  if(mode==='air'){field(c,w,h,radiation,shape);return}
  if(mode==='modes'){column(c,w,h,r.subarray(32,64));return}
  if(mode==='power'||mode==='spectrum'){
    const amplitudes=mode==='spectrum'?pressureBars(history):undefined
    const bars=amplitudes?amplitudes.length-1:3
    const stride=(w-48)/bars,base=h*.59,max=h*.31
    line(c,24,base,w-24,base,thin)
    for(let i=0;i<bars;i++){
      let value=0,desc=''
      if(!amplitudes){
        value=r[i+8]!;desc=['Blades','Column','Damping'][i]!
      }else{
        value=amplitudes[i+1]!
        desc=i%21===0?Math.round((i+1)*rate/history.length)+' Hz':''
      }
      const x=24+stride*i,bottom=mode==='spectrum'?h-54:base
      const height=mode==='spectrum'?Math.min(1,Math.log1p(value)/8)*(h-150):
        Math.tanh(value/.28)*max
      c.fillStyle=value<0||mode==='power'&&i===2?mint:gold
      c.fillRect(x+1,bottom,stride*.84,-height)
      c.fillStyle='#d8e0dd';c.textAlign='center'
      if(desc)c.fillText(desc,Math.min(w-28,x+stride*.42),h-32)
      if(mode==='power')c.fillText(value.toFixed(3)+' W',x+stride*.42,base-height+(value>=0?-12:12))
    }
    return
  }
  if(!scene)return
  const length=shape[10]![0]*1000
  const a=scene.project(0),b=scene.project(length)
  const angle=Math.atan2(b.y-a.y,b.x-a.x)
  if(mode==='bore'||flow){
    for(let i=0;i<32;i++){
      const x=i*length/31,p=scene.project(x),q=scene.project(x,shape[0]![3]*1000)
      c.save();c.translate(p.x,p.y);c.rotate(angle)
      if(mode==='bore'){
        // Neighbouring stations do not have equal spacing in perspective.
        const start=scene.project(Math.max(0,i-.5)*length/31)
        const end=scene.project(Math.min(31,i+.5)*length/31)
        const width=Math.abs((q.x-p.x)*Math.sin(angle)-(q.y-p.y)*Math.cos(angle))
        const left=Math.hypot(start.x-p.x,start.y-p.y),right=Math.hypot(end.x-p.x,end.y-p.y)
        c.fillStyle=r[i+32]!<0?mint:gold;c.globalAlpha=.13+.86*Math.tanh(Math.abs(r[i+32]!)/1350)
        c.fillRect(-left,-width,left+right+.5,2*width)
      }
      if(flow&&i%2===0){
        const dx=22*Math.tanh(r[i+64]!/180)
        c.globalAlpha=1;line(c,0,24,dx,24,mint)
        if(Math.abs(dx)>2)for(const s of [-3,3])line(c,dx,24,dx-Math.sign(dx)*4,24+s,mint)
      }
      c.restore()
    }
  }
  if(mode==='reed'&&labels){
    // A cambered slit closes from both ends. Even during contact a
    // central opening can pass a jet.
    const gap=probe.tip[0]!,a=9*Math.min(1,Math.max(0,(1+gap/75)*.5))
    if(probe.tip[4]!>0)for(const side of [-1,1]){
      const l=scene.project(0,side*9),contact=scene.project(0,side*a)
      c.lineWidth=3
      line(c,l.x,l.y,contact.x,contact.y,'#ff8047')
      dot(c,contact.x,contact.y,3,'#ff9557')
    }
    // From the player's end, the axis of the jet points almost into
    // the page. Trace its actual open section between the two blades.
    // The same 12× exaggeration as the blade mesh applies to z only.
    const jet=probe.tip[3]!
    if(a>0&&Math.abs(jet)>.5){
      c.beginPath()
      for(const side of [-1,1])for(const y of [-side*a,0,side*a]){
        const z=.006*Math.max(0,gap+75*(1-2*Math.abs(y)/9))
        const p=scene.project(0,y,side*z)
        c.lineTo(p.x,p.y)
      }
      c.closePath()
      c.fillStyle=mint;c.globalAlpha=.16+.43*Math.tanh(Math.abs(jet)/50);c.fill()
      c.globalAlpha=.93;c.strokeStyle=mint;c.lineWidth=1.4;c.stroke()
    }
    c.globalAlpha=1;c.lineWidth=1
    c.fillStyle=probe.tip[4]!>0?'#ff996b':mint
    c.fillText('Edge contact · '+(18-2*a).toFixed(2)+' / 18 mm',w>500?24:12,h-53)
    c.fillStyle=mint
    c.fillText((jet<-.5?'Out of reed':jet>.5?'Into reed':'Jet')+' · '+Math.abs(jet).toFixed(1)+' mL/s',w>500?24:12,h-35)
  }
  for(let j=0;j<10;j++){
    const [x,,wall,rad,az]=shape[j]!,p=scene.project(1000*x,0,1000*(wall+rad)*Math.cos(az))
    if(!p.front||!labels||mode==='reed')continue
    const lift=r[j+11]!,dir=az?-1:1,center=scene.project(1000*x),edge=scene.project(1000*x,11)
    const y=center.y+dir*(24+Math.hypot(center.y-edge.y,center.x-edge.x))
    line(c,p.x,p.y,p.x,y,'#bde2d992');dot(c,p.x,y,4,'#102225')
    c.strokeStyle=mint;c.stroke()
    if(lift<1)dot(c,p.x,y,3.4*(1-lift),mint)
  }
  if(labels){
    const parts:[number,string,number][]=mode==='reed'?[[1,'Slit',-1],[46,'Bridle',1]]:
      [[21,'Cane',-1],[88,'Socket',-1],[length-14,'Foot',1]]
    for(const [x,title,s] of parts){
      const p=scene.project(x),q=p.y+s*(w>550?65:43)
      const half=c.measureText(title).width/2+5
      if(!p.front||q<66||q>(mode==='reed'?h-66:h-21)||p.x<half||p.x>w-half)continue
      line(c,p.x,p.y+s*12,p.x,q,'#ffcd8860');dot(c,p.x,q,2,gold)
      c.fillStyle='#10191ced';c.beginPath();c.roundRect(p.x-half,q+s*12-9,2*half,18,4);c.fill()
      c.fillStyle=gold;c.textAlign='center';c.fillText(title,p.x,q+s*12)
    }
  }
}
