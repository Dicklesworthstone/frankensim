import './duduk.css'
import {stage,type Probe} from './dudukStage'
import {el,get,time,label,rate,panel,overlay,strip,Pages,views,type Take} from './dudukProbes'
import {performer} from './dudukLive'

const btn=(id:string)=>el<HTMLButtonElement>(id)
const select=(id:string)=>el<HTMLSelectElement>(id)
const input=(id:string)=>el<HTMLInputElement>(id)
const pressed=(button:HTMLElement,on:boolean)=>button.setAttribute('aria-pressed',String(on))
const say=(message:string)=>{el('notice').textContent=message}
const fail=(error:unknown)=>{say(String(error));console.error(error)}
const play=btn('play'),cue=select('cue'),material=select('material'),seat=select('seat'),seek=input('seek')
const clock=el('clock'),frame=select('frame'),audio=new Audio()
const idle:Probe={row:new Float32Array(96),tip:new Float32Array([300,0,0,0,0,0])}
const empty:Float32Array=new Float32Array(2048)
const presets:Record<string,string>={
  low:'Low E · 490 mm · custom hole positions and a compliant apricot wall.',
  a:'A body · 442 mm · the same hands and breath on the published layout. Listen for the shifted notes.',
  gold:'14K alloy · the same pressure now has to bend much stiffer blades. The near silence is part of the experiment.'
}
const manifests=new Map<string,Take>()
const tracks=new Map<string,string>()
let view='portrait',model='low',cursor=0,edition=0
let scene:Awaited<ReturnType<typeof stage>>,pages:Pages,take:Take,low:Take
let live:ReturnType<typeof performer>|undefined
let slow=false,loop=false,ready=false,exact=false,focus=0,lead=-1
let previous=-1,lastTick=0,lastPaint=0,slowFrom=0,slowTime=0,waitPage=-1

function progress(){
  const duration=take.seconds*rate
  cursor=Math.max(0,Math.min(duration-1,Math.round(cursor)))
  seek.valueAsNumber=cursor
  const t=cursor/rate
  const i=take.score.findIndex(p=>t<p.end)
  if(!loop)focus=i===-1?take.score.length-1:i
  cue.selectedIndex=focus
  const line=take.score[focus]!
  const note=t<line.end?line.notes.filter(([start])=>t>=start).at(-1):undefined
  const text=time(t)+' <span>/ '+time(take.seconds)+'</span>'
  if(clock.innerHTML!==text)clock.innerHTML=text
  el('sample').textContent='Sample '+cursor.toLocaleString('en-US')+' · '+(t*1000).toFixed(2)+' ms'
  el('note').textContent=note?'Score '+label(note[1])+' · '+line.title:'Rest'
  el('return').hidden=t>326
  strip(take,cursor,focus)
}
function setSlow(on:boolean){
  slow=on;pressed(btn('slow'),slow)
  if(on){audio.pause();slowTime=performance.now();slowFrom=cursor;lead=-1}
}
function seekTo(n:number,stop=false){
  if(stop){setSlow(false);audio.pause()}
  cursor=n;lead=-1;exact=true;previous=-1
  progress()
  if(slow)setSlow(true)
  if(ready)audio.currentTime=cursor/rate
}
function updatePlay(){
  const playing=!audio.paused
  play.textContent=playing?'Ⅱ':'▶'
  play.setAttribute('aria-label',playing?'Pause':'Play')
}
function start(){
  if(!ready||live)return
  setSlow(false)
  if(cursor+1>=take.seconds*rate)seekTo(0)
  if(exact)audio.currentTime=cursor/rate
  exact=false
  void audio.play().catch(fail)
}
function changeView(next:string){
  view=next;previous=-1
  for(const b of document.querySelectorAll<HTMLButtonElement>('[data-view]'))pressed(b,b.dataset.view===next)
  const [title,description]=views[next]!
  el('lens').textContent=next==='portrait'?material.selectedOptions[0]!.text:title
  el('hint').textContent=description
  const drawing=['air','power','modes','spectrum'].includes(next)
  el('space').style.visibility=drawing?'hidden':'visible'
  el('renderStatus').hidden=drawing
  for(const id of ['frame','back','reset','flow','labels'])el<HTMLButtonElement>(id).disabled=drawing
  if(!drawing){
    frame.value=next==='reed'?'tip':'whole'
    scene.reset(frame.value)
  }
}
async function manifest(id:string){
  if(!manifests.has(id)){
    const bytes=await get('./'+id+'/index.json',import.meta.env.DUDUK_SETS?.[id])
    const m:Take=JSON.parse(new TextDecoder().decode(bytes))
    if(m.geometry.length!==11||m.pages.length*2!==m.seconds||m.seconds!==424||m.score.length!==31)
      throw Error('Incomplete performance')
    manifests.set(id,m)
  }
  return manifests.get(id)!
}
async function switchTo(resume=false){
  const stamp=++edition,id=material.value,listener=seat.value
  ready=false;play.disabled=true;audio.pause();setSlow(false);lead=-1
  say('Opening the performance…')
  const data=await manifest(id)
  if(stamp!==edition)return
  if(data.scoreHash!==low.scoreHash)throw Error('Score differs across instruments')
  if(!pages||model!==id){
    model=id;take=data;pages=new Pages('./'+id+'/',take);waitPage=-1
    scene.build(take.geometry,id==='gold')
    el('caption').textContent=presets[id]+' · 20 Dec 2026'
    btn('contact').disabled=btn('before').disabled=!take.contacts.length
    changeView(view)
  }
  progress()
  const key=id+'/'+listener
  const file=async()=>{
    if(tracks.has(key))return tracks.get(key)!
    const bytes=await get('./'+key+'.flac',data.audio[listener])
    const url=URL.createObjectURL(new Blob([bytes],{type:'audio/flac'}))
    tracks.set(key,url)
    return url
  }
  const [url]=await Promise.all([file(),pages.load(Math.floor(cursor/96000))])
  if(stamp!==edition)return
  previous=-1
  audio.onloadedmetadata=()=>{
    if(stamp!==edition)return
    if(Math.abs(audio.duration-data.seconds)>.01){fail('Unexpected recording duration');return}
    ready=true;play.disabled=false;audio.currentTime=cursor/rate;exact=true
    say('');if(resume)start()
  }
  audio.src=url
}
function atContact(){
  if(!take.contacts.length)return
  const page=Math.floor(cursor/96000)
  let next=take.contacts.find(n=>n>cursor)??take.contacts[0]!
  const data=pages.cache.get(page)
  if(data){
    const tip=new Int16Array(data,768024,96000*6)
    for(let n=cursor%96000+1;n<96000;n++){
      if(tip[6*n+4]!>0&&tip[6*(n-1)+4]===0){next=96000*page+n;break}
    }
  }
  seekTo(next,true);changeView('reed')
}
function setLive(on:boolean){
  if(!!live===on)return
  for(const b of document.querySelectorAll<HTMLButtonElement>('[data-mode]'))pressed(b,(b.dataset.mode==='live')===on)
  for(const name of ['air','power'])document.querySelector<HTMLButtonElement>('[data-view='+name+']')!.disabled=on
  material.disabled=on;el('transport').hidden=on;el('live').hidden=!on
  el('material').closest<HTMLElement>('.material')!.style.visibility=on?'hidden':'visible'
  btn('contact').disabled=btn('before').disabled=on||!take.contacts.length
  if(on){
    audio.pause();setSlow(false);lead=-1
    if(model!=='low')scene.build(low.geometry,false)
    el('caption').textContent='Live · low E · direct microphone, no room. Press a note and vary the air or lip support.'
    live=performer(low,say)
  }else{
    live?.close();live=undefined;say('')
    if(model!=='low')scene.build(take.geometry,model==='gold')
    el('caption').textContent=presets[model]+' · 20 Dec 2026'
  }
  changeView('portrait')
  if(on)el('lens').textContent='Apricot · Low E'
}
function animate(ms:number){
  requestAnimationFrame(animate)
  if(!pages||ms-lastPaint<1000/60-1)return
  lastPaint=ms
  let p:Probe|undefined,inlet=empty,gaps=empty,field=empty
  if(live){
    const data=live.read()
    p=data?.probe??idle;inlet=data?.inlet??empty;gaps=data?.gaps??empty
  }else{
    if(slow){
      cursor=slowFrom+Math.floor((ms-slowTime)*rate/400000)
      if(cursor>=take.seconds*rate-1)setSlow(false)
      exact=true
    }else if(ready&&!audio.paused&&!audio.seeking)cursor=Math.round(audio.currentTime*rate)
    if(lead>=0&&cursor>=lead+rate*.28)seekTo(lead,true)
    if(loop&&cursor>=take.score[focus]!.end*rate&&!audio.paused)seekTo(take.score[focus]!.notes[0]![0]*rate-rate*.15)
    cursor=Math.min(take.seconds*rate-1,cursor)
    if(cursor!==previous||ms-lastTick>550){
      progress();lastTick=ms
    }
    const i=Math.floor(cursor/96000)
    if(i!==waitPage){
      waitPage=i
      for(const j of [i,i+1,i-1])void pages.load(j).catch(fail)
    }
    p=pages.probe(cursor)
    if(!p){
      if(ready)say('Loading the matching pressure samples…')
      return
    }
    if(el('notice').textContent?.startsWith('Loading the matching'))say('')
    inlet=pages.history(cursor,2048,2);gaps=pages.history(cursor,768,0)
    if(view==='air')field=pages.field(cursor)
  }
  if(!el('renderStatus').hidden)scene.draw(p,view==='bore')
  panel(p,inlet.subarray(-768),gaps)
  overlay(scene,view,p,live?low.geometry:take.geometry,inlet,field,input('labels').checked,input('flow').checked)
  previous=cursor
}
async function main(){
  const modal=el<HTMLDialogElement>('method')
  btn('about').onclick=()=>modal.showModal()
  btn('close').onclick=()=>modal.close()
  for(let i=0;i<10;i++)el('fingers').append(document.createElement('i'))
  ;[scene,low]=await Promise.all([stage(el<HTMLCanvasElement>('space'),el('renderStatus')),manifest('low')])
  for(const line of low.score)cue.add(new Option(time(line.notes[0]![0])+' · '+line.title))
  for(const b of document.querySelectorAll<HTMLButtonElement>('[data-view]'))b.onclick=()=>changeView(b.dataset.view!)
  for(const b of document.querySelectorAll<HTMLButtonElement>('[data-mode]'))b.onclick=()=>setLive(b.dataset.mode==='live')
  material.onchange=seat.onchange=()=>{void switchTo(!audio.paused).catch(fail)}
  frame.onchange=()=>scene.reset(frame.value)
  btn('reset').onclick=()=>scene.reset(frame.value)
  btn('back').onclick=()=>scene.turn()
  btn('expand').onclick=()=>pressed(btn('expand'),document.querySelector('main')!.classList.toggle('large'))
  play.onclick=()=>audio.paused?start():audio.pause()
  audio.onpause=audio.onplay=updatePlay
  audio.onerror=()=>fail(audio.error?.message??'Audio could not be decoded')
  audio.onended=()=>seekTo(0,true)
  seek.oninput=()=>{pressed(btn('loop'),loop=false);seekTo(seek.valueAsNumber)}
  cue.onchange=()=>{
    focus=cue.selectedIndex;seekTo(rate*(take.score[focus]!.notes[0]![0]-.15))
  }
  btn('return').onclick=()=>{pressed(btn('loop'),loop=false);seekTo(326*rate)}
  btn('loop').onclick=()=>{
    loop=!loop;pressed(btn('loop'),loop)
    if(loop&&cursor<take.score[focus]!.notes[0]![0]*rate)seekTo(rate*(take.score[focus]!.notes[0]![0]-.15))
  }
  btn('slow').onclick=()=>setSlow(!slow)
  for(const [i,name] of ['minus','plus'].entries())btn(name).onclick=()=>seekTo(cursor+(i?1:-1),true)
  btn('contact').onclick=atContact
  btn('before').onclick=()=>{
    if(!pages.probe(cursor)?.tip[4])atContact()
    const at=cursor
    seekTo(Math.max(0,at-1.9*rate),true)
    lead=at;start()
  }
  window.addEventListener('keydown',e=>{
    if(live||modal.open||e.target instanceof HTMLInputElement||e.target instanceof HTMLSelectElement)return
    if(e.code==='Space'&&!(e.target instanceof HTMLButtonElement)){e.preventDefault();play.click()}
    if(e.key==='ArrowRight'||e.key==='ArrowLeft'){
      e.preventDefault();seekTo(cursor+(e.key==='ArrowRight'?1:-1)*(e.shiftKey?rate:1),true)
    }
  })
  requestAnimationFrame(animate)
  await switchTo()
}
void main().catch(fail)
