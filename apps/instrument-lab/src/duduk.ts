import './duduk.css'
import {openPerformance} from './openPerformance'
import type {stage,Probe} from './dudukStage'
import {el,get,time,label,rate,panel,overlay,strip,Pages,views,jointsWidth,breathPanel,spectrumView,type Take} from './dudukProbes'
import {Spectrum,orderAt,timeOffset,windowSize} from './dudukSpectrum'
import {listening,performer,type Instant} from './dudukLive'
import {digitName,contactDiagram,jointAngles} from './windContacts'
import {LineError,onLine,program} from './insist'
import {byTouch,timelineKeys} from './handling'

const btn=(id:string)=>el<HTMLButtonElement>(id)
const select=(id:string)=>el<HTMLSelectElement>(id)
const input=(id:string)=>el<HTMLInputElement>(id)
const pressed=(button:HTMLElement,on:boolean)=>button.setAttribute('aria-pressed',String(on))
const say=(message:string)=>{el('notice').textContent=message}
const fail=(error:unknown)=>{
  say(error instanceof Error?error.message:String(error))
  console.error(error)
  btn('retry').hidden=false
}
const play=btn('play'),cue=select('cue'),material=select('material'),seat=select('seat'),seek=input('seek')
const clock=el('clock'),frame=select('frame'),audio=new Audio()
const hand=select('hand'),finger=select('finger')
const respiration=select('respiration')
const idle:Probe={row:new Float32Array(96),tip:new Float32Array([300,0,0,0,0,0])}
const shell=document.querySelector<HTMLElement>('.shell')!
const empty:Float32Array=new Float32Array(windowSize),idleScope=new Spectrum()
let historyMode=true
const presets:Record<string,string>={
  low:'Low E · 490 mm · custom hole positions and a compliant apricot wall.',
  a:'A body · 442 mm · the same gestures on a shorter bore. Listen for shifted pitches and the high note that falls away before D.',
  gold:'14K alloy · stiffer blades can stay open and spend the player’s air. The near silence is part of the experiment.'
}
const manifests=new Map<string,Take>()
const tracks=new Map<string,string>()
let view='portrait',model='low',cursor=0,edition=0
let requestedView=view
let scene:Awaited<ReturnType<typeof stage>>,pages:Pages,take:Take,low:Take
let live:ReturnType<typeof performer>|undefined
let slow=false,loop=false,ready=false,exact=false,focus=0,lead=-1
let previous=-1,lastPaint=0,slowFrom=0,slowTime=0,waitPage=-1
let trackRequest:AbortController|undefined,lastLive:Instant|undefined,lastPage=-1
let resumeAfterLoad=false
let divisor=400,slowUntil=Infinity
let offline=false,dry=0
if(byTouch())views.portrait![1]='Drag to rotate · two fingers to zoom and pan'
function repaint(){previous=-1}
onLine(lost=>{
  offline=lost
  say(lost?'The connection was lost. Loading goes on as soon as it is back.':ready||live?'':'Opening the performance…')
})

function phraseStart(){
  // Into the distance follows its neighbour by only 110 ms. A fixed
  // pre-roll there would select and loop the end of the preceding phrase.
  const rest=take.score[focus-1]?.end??0
  return Math.round(rate*Math.max(rest,take.score[focus]!.notes[0]![0]-.15))
}

function progress(){
  const duration=take.seconds*rate
  cursor=Math.max(0,Math.min(duration-1,Math.round(cursor)))
  seek.valueAsNumber=cursor
  const t=cursor/rate
  const i=take.score.findIndex(p=>t<p.end)
  // A manual step or a contact jump can cross the loop boundary.
  const here=i===-1?take.score.length-1:i
  if(loop&&here!==focus)pressed(btn('loop'),loop=false)
  focus=here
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
function setSlow(on:boolean,speed=400,end=Infinity){
  divisor=speed;slowUntil=end
  slow=on;pressed(btn('slow'),slow&&divisor===400);pressed(btn('squeeze'),slow&&(divisor===8||divisor===32))
  pressed(btn('watchTouch'),slow&&divisor===16)
  if(on){audio.pause();slowTime=performance.now();slowFrom=cursor;lead=-1}
}
function seekTo(n:number,stop=false){
  // A new destination cancels a bounded finger or breath replay. The
  // old end time must never pull the cursor back from a later phrase.
  if(stop||slowUntil!==Infinity){setSlow(false);audio.pause();resumeAfterLoad=false}
  cursor=n;lead=-1;exact=true;previous=-1
  progress()
  if(slow)setSlow(true,divisor,slowUntil)
  if(ready)audio.currentTime=cursor/rate
}
function updatePlay(){
  const playing=!audio.paused
  play.textContent=playing?'Ⅱ':'▶'
  play.setAttribute('aria-label',playing?'Pause':'Play')
}
function resetView(){
  scene?.reset(view==='hands'?hand.value:view==='breathing'?respiration.value:frame.value,finger.selectedIndex)
}
function start(){
  if(!ready||live)return
  const stamp=edition
  setSlow(false)
  if(cursor+1>=take.seconds*rate)seekTo(0)
  if(exact)audio.currentTime=cursor/rate
  exact=false
  void audio.play().catch(e=>{
    if(e.name!=='AbortError'&&stamp===edition&&ready&&!live)fail(e)
  })
}
function changeView(next:string){
  requestedView=next
  if(!scene&&(next==='portrait'||next==='reed'||next==='bore'))next='spectrum'
  view=next;previous=-1
  for(const b of document.querySelectorAll<HTMLButtonElement>('[data-view]'))pressed(b,b.dataset.view===next)
  const [title,description]=views[next]!
  el('lens').textContent=next==='portrait'?live?'Apricot · Low E':material.selectedOptions[0]!.text:title
  const history=next==='spectrum'&&historyMode
  el('hint').textContent=history?(live?'Inlet pressure · Last 2 seconds · 85 ms window':'Inlet pressure · 85 ms window · Tap to inspect'):description
  el('bands').hidden=next!=='spectrum'
  el('peak').hidden=!history
  el('projection').hidden=next!=='modes'
  el('ink').classList.toggle('inspectTime',next==='modes'||history&&!live)
  const manual=next==='hands',breathing=next==='breathing'
  const lungs=breathing&&!!scene&&respiration.value==='chest'
  const oral=breathing&&!!scene&&respiration.value==='oral'
  const lips=breathing&&!!scene&&respiration.value==='lips'
  const drawing=!scene||['air','power','modes','spectrum'].includes(next)||breathing&&!lungs&&!oral&&!lips
  respiration.hidden=!breathing||!scene
  if(lungs){
    el('lens').textContent='Inside a breath'
    el('hint').textContent='Drag to rotate · air above residual volume'
  }
  if(oral){
    el('lens').textContent='Tongue and reed'
    el('hint').textContent='Median section · drag to rotate'
  }
  if(lips){
    el('lens').textContent='Lips and cheeks'
    el('hint').textContent='Lip seal · drag to rotate'
  }
  el('space').setAttribute('aria-label',lungs?'Rotatable lungs, ribs and diaphragm':
    lips?'Lips around the cane and the changing volume of air in the cheeks':
    oral?'Section through the jaw, tongue, lips and both reed blades':'Rotatable three dimensional duduk')
  if(manual&&!scene)el('hint').textContent='Choose a finger to see its pad and contact around the rim.'
  for(const id of ['hand','expose'])el(id).hidden=!manual||!scene
  el('anatomy').hidden=!manual
  el('standard').hidden=manual||breathing
  el('mouth').hidden=!breathing
  el('inhale').hidden=!breathing||!!live
  for(const id of ['frame','river'])el(id).hidden=manual||drawing||breathing
  el('labels').closest('label')!.hidden=drawing
  for(const id of ['back','reset'])el(id).hidden=drawing
  if(((divisor===8||divisor===32)&&!breathing)||(divisor===16&&!manual))setSlow(false)
  el('space').style.visibility=drawing?'hidden':'visible'
  el('renderStatus').hidden=drawing
  for(const id of ['frame','back','reset','flow','labels'])el<HTMLButtonElement>(id).disabled=drawing
  if(scene&&!drawing){
    frame.value=next==='reed'?'tip':'whole'
    resetView()
  }
}
async function manifest(id:string){
  if(!manifests.has(id)){
    const bytes=await get('./'+id+'/index.json',import.meta.env.DUDUK_SETS?.[id])
    const m:Take=JSON.parse(new TextDecoder().decode(bytes))
    if(m.instrument!==id||m.geometry.length!==11||m.grip.length!==10||m.grip.some(g=>g.length!==15)||
      m.edge!==75||m.playerWidth!==jointsWidth||m.vocal.length!==43||m.pages.length*2!==m.seconds||
      m.seconds!==424||m.score.length!==31||!Array.isArray(m.releases)||m.fingerContacts?.length!==10||
      !m.tongueContacts?.length)
      throw Error('Incomplete performance')
    manifests.set(id,m)
  }
  return manifests.get(id)!
}
function useTake(data:Take){
  const id=data.instrument
  pages?.focus(-3)
  model=id;take=data;pages=new Pages('./'+id+'/',take);waitPage=-1
  scene?.build(take.geometry,id==='gold',take.grip)
  nameFingers(take)
  el('caption').textContent=presets[id]+' · 21 Dec 2026'
  btn('contact').disabled=btn('before').disabled=!take.contacts.length
  btn('release').disabled=!take.releases.length
  changeView(requestedView)
}
async function switchTo(resume=false){
  const stamp=++edition,id=material.value,listener=seat.value
  trackRequest?.abort()
  const request=trackRequest=new AbortController()
  btn('retry').hidden=true
  audio.onloadedmetadata=audio.onerror=null
  resumeAfterLoad=resumeAfterLoad||resume
  ready=false;play.disabled=true;audio.pause();setSlow(false);lead=-1
  el('landings').hidden=true
  say('Opening the performance…')
  try{
  const data=await manifest(id)
  if(stamp!==edition)return
  if(data.scoreHash!==low.scoreHash)throw Error('Score differs across instruments')
  if(!pages||model!==id)useTake(data)
  progress()
  const key=id+'/'+listener
  const file=async()=>{
    const existing=tracks.get(key)
    if(existing){tracks.delete(key);tracks.set(key,existing);return existing}
    const bytes=await get('./'+key+'.flac',data.audio[listener],request.signal)
    if(stamp!==edition)return ''
    const url=URL.createObjectURL(new Blob([bytes],{type:'audio/flac'}))
    tracks.set(key,url)
    while(tracks.size>3){
      const [first,old]=tracks.entries().next().value!
      tracks.delete(first);URL.revokeObjectURL(old)
    }
    return url
  }
  // The public worker verifies the FLAC before sending a byte range.
  // A static copy, or a browser which cannot seek in the stream, can
  // still play the complete, locally verified file.
  const hash=data.audio[listener]
  const stream=location.hostname==='frankensim.org'&&hash&&!tracks.has(key)
  const [url]=await Promise.all([stream?'./listen/'+hash+'/'+key+'.flac':file(),pages.load(Math.floor(cursor/96000))])
  if(stamp!==edition)return
  previous=-1
  let source=url,recovering=false
  const recover=(reason:string)=>{
    if(stamp!==edition)return
    if(recovering)return
    resumeAfterLoad||=!audio.paused&&!live
    audio.pause()
    ready=false;play.disabled=true
    if(live)return
    if(stream&&source===url){
      recovering=true
      say('Loading the complete recording…')
      void file().then(blob=>{
        if(stamp!==edition)return
        recovering=false
        audio.src=source=blob
      }).catch(e=>{if(stamp===edition)fail(e)})
      return
    }
    if(tracks.get(key)===source){tracks.delete(key);URL.revokeObjectURL(source)}
    fail(reason)
  }
  // The recording arrives as it plays. Safari does not go back to a
  // stream it has lost, so ask for it again after eight silent seconds.
  audio.onplaying=()=>clearTimeout(dry)
  audio.onwaiting=()=>{
    clearTimeout(dry)
    dry=window.setTimeout(()=>{
      if(stamp!==edition||recovering||!ready||live||audio.paused)return
      say('The sound stopped arriving. Loading it again…')
      resumeAfterLoad=true;ready=false;play.disabled=true;audio.pause()
      audio.src=source
    },8000)
  }
  // Nor may an opening wait for ever on a stream that never answers.
  const patience=()=>{
    if(ready||recovering)return
    clearTimeout(dry)
    dry=window.setTimeout(()=>{if(!ready)recover('The sound did not arrive')},8000)
  }
  audio.onprogress=patience
  audio.onerror=()=>recover(audio.error?.message??'Audio could not be decoded')
  audio.onloadedmetadata=()=>{
    if(stamp!==edition||recovering)return
    clearTimeout(dry)
    if(!Number.isFinite(audio.duration)||Math.abs(audio.duration-data.seconds)>.01){
      recover('Unexpected recording duration');return
    }
    ready=true;play.disabled=false;audio.currentTime=cursor/rate;exact=true
    showTouches()
    say('');if(resumeAfterLoad)start()
    resumeAfterLoad=false
  }
  patience()
  audio.src=url
  }catch(e){if(stamp===edition)fail(e)}
}
async function atEdge(closing:boolean,listen=false){
  const edges=closing?take.contacts:take.releases
  if(!ready||live||!edges.length)return
  setSlow(false);audio.pause()
  const from=cursor,page=Math.floor(from/96000),source=pages,version=edition
  await source.load(page)
  if(cursor!==from||version!==edition||live||!audio.paused||slow)return
  let next=edges.find(n=>n>from)??edges[0]!
  const entry=source.cache.get(page)
  if(!entry)return
  const tip=new Int16Array(entry,768024,96000*6)
  for(let n=from%96000+1;n<96000;n++){
    if((tip[6*n+4]!>0)===closing&&(tip[6*(n-1)+4]!>0)!==closing){
      next=96000*page+n;break
    }
  }
  changeView('reed')
  if(listen)leadIn(next)
  else seekTo(next,true)
}
function leadIn(at:number){
  if(live||!ready)return
  if(loop)pressed(btn('loop'),loop=false)
  seekTo(Math.max(0,at-1.9*rate),true)
  lead=at;start()
}
function refill(action:'next'|'watch'|'listen'){
  if(live||!ready)return
  if(slow&&(divisor===8||divisor===32)&&action==='watch'){setSlow(false);return}
  pressed(btn('loop'),loop=false)
  if(select('breathEvent').value==='stroke'){
    // These are observed changes of sign in the tip load at 500 Hz.
    // Keep the same attack accessible after watching the release.
    const [touch,free]=take.tongueContacts.find(([a,b])=>action==='next'?a>cursor:b+rate*.25>=cursor)
      ??take.tongueContacts[0]!
    if(action==='listen'){leadIn(free);return}
    seekTo(action==='next'?touch:touch-.026*rate,true)
    if(action==='watch')setSlow(true,32,free+.142*rate)
    return
  }
  if(!take.refills.length)return
  const t=cursor/rate
  const time=take.refills.find(s=>s>t+(action==='next'?.05:-.65))??take.refills[0]!
  if(action==='listen'){leadIn(time*rate);return}
  seekTo(rate*(time-(action==='watch'?.61:0)),true)
  if(action==='watch')setSlow(true,8,Math.round(rate*(time+.58)))
}
function nameFingers(t:Take){
  // The thumb and index trade hole numbers on the shorter instrument.
  const current=finger.value
  finger.replaceChildren()
  for(let i=0;i<10;i++){
    finger.add(new Option(digitName(i,t.grip)))
    el('fingers').children[i]!.classList.toggle('rear',!!t.geometry[i]![4])
  }
  finger.value=current||digitName(6,t.grip)
  hand.querySelector('option[value=lever]')!.textContent=t.instrument==='a'?'Knee vent':'Thumb key'
  if(view==='hands'&&hand.value==='digit')scene?.reset('digit',finger.selectedIndex)
  if(view==='hands'&&hand.value==='lever')scene?.reset('lever',9)
}
function showTouches(){
  el('landings').hidden=!!live||!ready||!take.fingerContacts[finger.selectedIndex]?.length
}
function chooseDigit(i:number){
  if(divisor===16)setSlow(false)
  finger.selectedIndex=i
  if(hand.value==='digit')scene?.reset('digit',i)
  showTouches()
  repaint()
}
function touch(action:'next'|'watch'|'listen'){
  if(live||!ready)return
  if(slow&&divisor===16&&action==='watch'){setSlow(false);return}
  const points=take.fingerContacts[finger.selectedIndex]!
  if(!points.length)return
  // Keep the same landing available after slow motion stops.
  const after=action==='next'?cursor:cursor-rate*.13
  const at=points.find(n=>n>after)??points[0]!
  if(action==='listen'){leadIn(at);return}
  pressed(btn('loop'),loop=false)
  seekTo(action==='watch'?at-.16*rate:at,true)
  if(action==='watch')setSlow(true,16,at+.12*rate)
}
function handPanel(probe:Probe,t:Take){
  const p=probe.player
  if(!p)return
  const i=finger.selectedIndex,g=t.grip[i]!,thumb=g[5]!<0
  const v=(j:number)=>p[8*i+j]!
  const force=v(3)
  el('force').textContent=force>0&&force<.001?'<0.001':force.toFixed(force>0&&force<.1?3:2)
  el('pulp').textContent=v(1).toFixed(2)
  el('flex').textContent=v(4).toFixed(2)+' N'
  el('extend').textContent=v(5).toFixed(2)+' N'
  el('ligament').textContent=v(6).toFixed(2)+' mN·m'
  el('flank').textContent=p[118+i]!.toFixed(3)+' N'
  const a=jointAngles(t.grip,i,p)
  el('joint').textContent=(thumb?['CMC','MCP','IP']:['MCP','PIP','DIP'])
    .map((name,j)=>name+' '+a[j]+'°').join('  ')
  el('instruction').textContent=i===9?t.instrument==='a'?'Thumb on wood · knee clearance '+Math.max(0,p[87]!).toFixed(2)+' mm':
    'Rocker '+(p[85]!*180/Math.PI).toFixed(1)+'° · pad lift '+(probe.row[20]!*4.5).toFixed(2)+' mm':
    'Hole '+(i+1)+' · '+(7*probe.row[11+i]!).toFixed(2)+' mm effective gap'+
    (thumb?'':' · '+Number((p[98+2*i]!*180/Math.PI).toFixed(1))+'° spread')
  contactDiagram(el<HTMLCanvasElement>(scene?'touch':'ink'),v(1),v(2),v(3),i===9,Math.round(p[99+i*2]!))
}
function setLive(on:boolean,sound?:AudioContext){
  if(on&&live?.failed){live.close();live=undefined}
  if(!!live===on)return
  if(on){
    say('');btn('retry').hidden=true
    try{live=performer(low,say,sound)}catch(e){fail(e);return}
    // No performance request should report into the keyboard. Revisit
    // this page on return, even if a failed request left the cursor here.
    pages.focus(-3);waitPage=-1
    if(!ready){edition++;trackRequest?.abort()}
    resumeAfterLoad=false
  }
  for(const b of document.querySelectorAll<HTMLButtonElement>('[data-mode]'))pressed(b,(b.dataset.mode==='live')===on)
  document.querySelector<HTMLButtonElement>('[data-view=air]')!.disabled=on
  material.disabled=on;el('transport').hidden=on;el('live').hidden=!on
  material.closest<HTMLElement>('.material')!.hidden=on
  el('contact').closest<HTMLElement>('.jump')!.hidden=on
  btn('contact').disabled=btn('before').disabled=on||!take.contacts.length
  btn('release').disabled=on||!take.releases.length
  if(on){
    audio.pause();setSlow(false);lead=-1
    if(model!=='low'){
      scene?.build(low.geometry,false,low.grip)
      nameFingers(low)
    }
    el('caption').textContent='Live · low E · direct mic. The bridle sets the resting gap. Try narrowing it on A3 (F), then G4 (C).'
  }else{
    live?.close();live=undefined;lastLive=undefined;say('')
    if(model!=='low'){
      scene?.build(take.geometry,model==='gold',take.grip)
      nameFingers(take)
    }
    el('caption').textContent=presets[model]+' · 21 Dec 2026'
    if(!ready)void switchTo()
  }
  showTouches()
  changeView('portrait')
}
function bounds(){
  if(lead>=0&&cursor>=lead+rate*.28)seekTo(lead,true)
  if(loop&&cursor>=take.score[focus]!.end*rate&&(slow||!audio.paused))seekTo(phraseStart())
}
// The drawing loop rests in a hidden tab. The music does not.
audio.ontimeupdate=()=>{
  if(!document.hidden||!ready||live||audio.paused||audio.seeking)return
  cursor=Math.round(audio.currentTime*rate)
  bounds()
}
function animate(ms:number){
  requestAnimationFrame(animate)
  if(!pages||ms-lastPaint<1000/60-1)return
  lastPaint=ms
  const redraw=scene&&!el('renderStatus').hidden&&scene.needsDraw()
  let p:Probe|undefined,inlet=empty,gaps=empty,field=empty.subarray(0,0)
  if(live){
    const data=live.read()
    if(data===lastLive&&previous!==-1&&!redraw)return
    lastLive=data
    p=data?.probe??idle;inlet=data?.inlet??empty;gaps=data?.gaps??empty
  }else{
    if(slow){
      cursor=Math.min(slowUntil,slowFrom+Math.floor(Math.max(0,ms-slowTime)*rate/(divisor*1000)))
      if(cursor>=take.seconds*rate-1||cursor>=slowUntil)setSlow(false)
      exact=true
    }else if(ready&&!audio.paused&&!audio.seeking)cursor=Math.round(audio.currentTime*rate)
    bounds()
    cursor=Math.min(take.seconds*rate-1,cursor)
    if(previous===cursor&&!redraw&&lastPage===pages.revision)return
    if(cursor!==previous)progress()
    const i=Math.floor(cursor/96000)
    if(i!==waitPage){
      waitPage=i
      pages.focus(i)
      // A neighbour that is missing matters once the music gets there.
      for(const j of [i,i+1,i-1])void pages.load(j).catch(e=>{if(j===waitPage)fail(e)})
    }
    p=pages.probe(cursor)
    if(!p){
      // Do not skip the landing while fetching a distant hand pose.
      if(slow){slowFrom=cursor;slowTime=ms}
      if(shell.ariaBusy!=='true')shell.ariaBusy='true'
      if(ready&&!offline&&btn('retry').hidden)say('Loading the matching pressure samples…')
      return
    }
    if(el('notice').textContent?.startsWith('Loading the matching'))say('')
    lastPage=pages.revision
    inlet=pages.history(cursor,view==='spectrum'&&historyMode?windowSize:2048,2)
    if(pages.hasWindow(cursor,768))gaps=pages.history(cursor,768,0)
    else gaps=empty.subarray(0,0)
    if(view==='air')field=pages.field(cursor)
  }
  if(shell.ariaBusy==='true')shell.ariaBusy='false'
  if(!el('renderStatus').hidden)scene?.draw(p,view,input('xray').checked)
  if(view==='breathing')breathPanel(p,live?low:take,el('renderStatus').hidden?undefined:scene,input('labels').checked)
  else{
    if(view==='hands')handPanel(p,live?low:take)
    else panel(p,inlet.subarray(-768),gaps)
    if(view==='spectrum'&&historyMode){
      const scope=live?lastLive?.spectrum??idleScope:pages.spectrum
      const loaded=live?!!lastLive:pages.hasWindow(cursor)
      spectrumView(scope,live?scope.end:cursor,loaded?inlet:undefined)
    }else if(view!=='hands'||scene){
      const bars=view==='spectrum'&&(live?lastLive:pages.hasWindow(cursor,2048))?inlet.subarray(-2048):inlet.subarray(0,0)
      overlay(scene,view,p,live?low.geometry:take.geometry,bars,field,input('labels').checked,input('flow').checked)
    }
  }
  previous=cursor
}
async function prepareScene(){
  el('touch').hidden=true
  let why='Requires WebGL 2 or WebGPU'
  try{
    const {stage}=await program(()=>import('./dudukStage'))
    const next=await stage(el<HTMLCanvasElement>('space'),el('renderStatus'),chooseDigit)
    if(next){
      // The listener may already have changed body, view or playing mode.
      const current=live?low:take
      if(current)next.build(current.geometry,current.instrument==='gold',current.grip)
      scene=next
      el('touch').hidden=false
      if(current)changeView(requestedView)
      return
    }
  }catch(error){
    console.warn('Duduk view',error)
    if(error instanceof LineError){
      why='The 3D view did not arrive'
      el('flat').textContent=why+'. Reload the page to try again · 2D views active'
    }
  }
  el('flat').hidden=false
  for(const name of ['portrait','reed','bore']){
    const tab=document.querySelector<HTMLButtonElement>(`[data-view=${name}]`)!
    tab.disabled=true;tab.title=why
  }
}
async function main(){
  // Once the low-body manifest is available we can retry just the track.
  btn('retry').onclick=()=>location.reload()
  const modal=el<HTMLDialogElement>('method')
  btn('about').onclick=()=>{live?.stop();modal.showModal()}
  btn('close').onclick=()=>modal.close()
  const instrument=document.querySelector<HTMLButtonElement>('[data-mode=live]')!
  let keyboard=await openPerformance('Duduk · Only I Will Remain',
    'Watch the double reed and follow 31 phrases. Playing uses about 33 MB a minute. Choose Play it above to play the instrument without loading the solo.',
    '5',instrument)
  let sound:AudioContext|undefined
  const tapped=()=>{
    keyboard=true
    try{sound??=listening()}catch{/* performer() says what is missing */}
    say('Opening the instrument…')
  }
  if(keyboard)tapped()
  // These work before the performance has arrived.
  instrument.onclick=tapped
  for(const b of document.querySelectorAll<HTMLButtonElement>('[data-view]'))b.onclick=()=>changeView(b.dataset.view!)
  for(let i=0;i<10;i++)el('fingers').append(document.createElement('i'))
  void prepareScene()
  low=await manifest('low')
  for(const line of low.score)cue.add(new Option(time(line.notes[0]![0])+' · '+line.title))
  if(keyboard){
    useTake(low)
    setLive(true,sound)
    // A device unable to open the keyboard has not requested the solo.
    if(!live)return
  }
  const loading=keyboard?undefined:switchTo()
  btn('retry').onclick=()=>{waitPage=-1;repaint();void switchTo(!audio.paused)}
  for(const id of ['xray','flow','labels'])input(id).onchange=repaint
  new ResizeObserver(repaint).observe(el('scene'))
  const order=el<HTMLSelectElement>('order')
  for(let i=1;i<16;i+=2)order.add(new Option('Order '+i))
  order.onchange=repaint
  el('rangePa').onchange=repaint
  for(const id of ['history','instant'])btn(id).onclick=()=>{
    historyMode=id==='history'
    pressed(btn('history'),historyMode);pressed(btn('instant'),!historyMode)
    changeView('spectrum')
  }
  el('ink').onclick=e=>{
    const box=el('ink').getBoundingClientRect()
    if(view==='modes'){
      const i=orderAt(e.clientX-box.left,e.clientY-box.top,box.width,box.height)
      if(i!==undefined){order.selectedIndex=i;repaint()}
      return
    }
    if(live||view!=='spectrum'||!historyMode)return
    const dt=timeOffset(e.clientX-box.left,e.clientY-box.top,box.width,box.height)
    if(dt!==undefined)seekTo(cursor+dt,true)
  }
  for(const b of document.querySelectorAll<HTMLButtonElement>('[data-mode]'))b.onclick=()=>setLive(b.dataset.mode==='live')
  material.onchange=seat.onchange=()=>{void switchTo(!audio.paused).catch(fail)}
  frame.onchange=()=>scene?.reset(frame.value)
  btn('reset').onclick=resetView
  respiration.onchange=()=>{
    if(respiration.value!=='path'&&!live){
      const choice=select('breathEvent'),event=respiration.value==='oral'?'stroke':'refill'
      if(choice.value!==event){
        choice.value=event;choice.dispatchEvent(new Event('change'))
      }
    }
    changeView('breathing')
  }
  hand.onchange=()=>{
    if(hand.value==='lever')finger.selectedIndex=9
    if(hand.value==='left'&&finger.selectedIndex>=5)finger.selectedIndex=2
    if(hand.value==='right'&&(finger.selectedIndex<5||finger.selectedIndex===9))finger.selectedIndex=6
    chooseDigit(finger.selectedIndex)
    if(hand.value!=='digit')scene?.reset(hand.value)
  }
  finger.onchange=()=>{
    chooseDigit(finger.selectedIndex)
    if(hand.value==='both'||hand.value==='digit')return
    hand.value=finger.selectedIndex<5?'left':finger.selectedIndex===9?'lever':'right'
    scene?.reset(hand.value)
  }
  btn('back').onclick=()=>scene?.turn(view==='bore')
  btn('expand').onclick=()=>pressed(btn('expand'),document.querySelector('main')!.classList.toggle('large'))
  play.onclick=()=>{
    if(audio.paused)start()
    else{lead=-1;audio.pause()}
  }
  audio.onpause=audio.onplay=updatePlay
  audio.onended=()=>seekTo(0,true)
  seek.oninput=()=>{pressed(btn('loop'),loop=false);seekTo(seek.valueAsNumber)}
  timelineKeys(seek,rate,()=>play.click())
  cue.onchange=()=>{
    focus=cue.selectedIndex;seekTo(phraseStart())
  }
  btn('return').onclick=()=>{pressed(btn('loop'),loop=false);seekTo(326*rate)}
  btn('loop').onclick=()=>{
    loop=!loop;pressed(btn('loop'),loop)
    if(loop&&cursor<take.score[focus]!.notes[0]![0]*rate)seekTo(phraseStart())
  }
  btn('slow').onclick=()=>setSlow(!slow||divisor!==400)
  select('breathEvent').onchange=()=>{
    setSlow(false)
    btn('squeeze').textContent=select('breathEvent').value==='stroke'?'Watch 1/32×':'Watch ⅛×'
  }
  btn('nextInhale').onclick=()=>refill('next')
  btn('squeeze').onclick=()=>refill('watch')
  btn('refillSound').onclick=()=>refill('listen')
  btn('nextTouch').onclick=()=>touch('next')
  btn('watchTouch').onclick=()=>touch('watch')
  btn('hearTouch').onclick=()=>touch('listen')
  for(const [i,name] of ['minus','plus'].entries())btn(name).onclick=()=>seekTo(cursor+(i?1:-1),true)
  btn('contact').onclick=()=>void atEdge(true).catch(fail)
  btn('release').onclick=()=>void atEdge(false).catch(fail)
  btn('before').onclick=()=>{
    if(!pages.probe(cursor)?.tip[4])void atEdge(true,true).catch(fail)
    else leadIn(cursor)
  }
  window.addEventListener('keydown',e=>{
    if(live||modal.open||e.target instanceof HTMLInputElement||e.target instanceof HTMLSelectElement)return
    // The browser's own shortcuts, going back among them.
    if(e.ctrlKey||e.metaKey||e.altKey)return
    if(e.code==='Space'&&!(e.target instanceof HTMLButtonElement)){e.preventDefault();play.click()}
    if(e.key==='ArrowRight'||e.key==='ArrowLeft'){
      e.preventDefault();seekTo(cursor+(e.key==='ArrowRight'?1:-1)*(e.shiftKey?rate:1),true)
    }
  })
  requestAnimationFrame(animate)
  await loading
}
void main().catch(fail)
