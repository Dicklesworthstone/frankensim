'use strict'
const $=id=>document.getElementById(id)
const names=['C','C♯','D','D♯','E','F','F♯','G','G♯','A','A♯','B']
const label=midi=>names[midi%12]+(Math.floor(midi/12)-1)
const roots=[55,62,69,76]
const codes=['Z','S','X','D','C','V','G','B','H','N','M','K',',','Q','2','W','3','E','R','5','T','6','Y','U','8','I','9','O','0','P','[','-',']','=','\\']
const symbols={',':'Comma','[':'BracketLeft',']':'BracketRight','-':'Minus','=':'Equal','\\':'Backslash'}
const map=new Map(codes.map((key,index)=>[symbols[key]??(/^\d$/.test(key)?'Digit':'Key')+key,55+index-(index>12?1:0)]))
const held=new Map(), buttons=[], strings=[], dots=[], numbers=[]
const stringKeys=roots.map(()=>[]), pianoKeys=[], pads=[]
const swipes=new Map()
let melody=true, phraseId=0, demonstrating
// The newest MIDI key's controllers. They bend the slider settings, never move them.
let player, ports, midiPlayer, midiDevice
let offerMidi=typeof navigator.requestMIDIAccess==='function'
let expression
let stroke='legato'
const strokes=document.querySelectorAll('#articulation button')
// Immediately below the open G. These switches pass through the shared
// MIDI receiver but never enter its held-note or pedal state.
const firstSwitch=48
strokes.forEach((b,i)=>b.dataset.key=label(firstSwitch+i))
const hints={
  legato:'Overlap notes for one stroke.',
  detache:'Each fresh note has its own bow.',
  martele:'The hair catches, then the arm accelerates.',
  staccato:'A short stroke, even when you hold a key.',
  spiccato:'One bounce per note. Repeat a key to alternate bows.',
  portato:'Overlap notes for gentle accents on one bow.',
  tremolo:'Hold a note for rapid changes of bow.'
}
const sliders=[$('dynamic'),$('pressure'),$('vibrato')]
const tremoloRate=$('tremoloRate')
const contactPoint=$('contactPoint'),autoContact=$('autoContact')
let automatic=true
// These numbers move with every stroke. Nobody wants each of them read out.
for(const o of document.querySelectorAll('output'))o.setAttribute('aria-live','off')
function showDistance(mm){
  const value=mm.toFixed(1)+' mm'
  if($('distance').value!==value)$('distance').value=value
}
function chooseStation(auto){
  automatic=auto
  autoContact.setAttribute('aria-pressed',String(auto))
  if(auto)contactPoint.value=contactPoint.defaultValue
  contactPoint.setAttribute('aria-valuetext',auto?'Automatic':contactPoint.value+' millimetres from bridge')
  if(!playing.size)showDistance(+contactPoint.value)
  options()
}
const ns='http://www.w3.org/2000/svg'
function shape(group,tag,attrs){
  const el=document.createElementNS(ns,tag)
  for(const [name,value] of Object.entries(attrs))el.setAttribute(name,value)
  $(group).append(el)
  return el
}
// Orthographic Il Cannone plate, 4 px/mm, viewed from stage +Z.
// The projected endpoints are (z,x) in mm from violin_fields' BRIDGE and
// NUT. Each string's actual length in the acoustic card includes depth.
const lengths=JSON.parse($('strings').dataset.lengths)
const setup=JSON.parse($('strings').dataset.setup)
const bridgeX=setup.bridge[0][2]*1000,bridgeY=setup.bridge.map(p=>p[0]*1000)
const nutX=setup.nut.map(p=>p[2]*1000),nutY=setup.nut.map(p=>p[0]*1000)
function xString(i,fraction){
  return bridgeX+(nutX[i]-bridgeX)*fraction
}
function yString(i,x){
  return bridgeY[i]+(nutY[i]-bridgeY[i])*(x-bridgeX)/(nutX[i]-bridgeX)
}
for(let i=0;i<4;i++){
  strings.push(shape('strings','line',{x1:bridgeX,y1:bridgeY[i],x2:nutX[i],y2:nutY[i],
    'vector-effect':'non-scaling-stroke','stroke-width':1.18-.14*i,stroke:'#ffe1ad'}))
  dots.push(shape('fingers','circle',{r:5.7,fill:'#82e1cd',stroke:'#0f2225','stroke-width':1.5,opacity:0}))
  numbers.push(shape('fingers','text',{fill:'#0f2225','font-size':8,'font-weight':700,'text-anchor':'middle'}))
}
function makeKey(parent,midi,string){
  const b=document.createElement('button')
  const sharp=names[midi%12].includes('♯')
  b.dataset.midi=midi
  if(string!==undefined)b.dataset.string=string
  if(sharp)b.classList.add('sharp')
  b.setAttribute('aria-label',label(midi)+(string===undefined?'':' on '+label(roots[string])))
  const pitch=document.createElement('span')
  pitch.textContent=string===undefined?(sharp?'':label(midi)):names[midi%12]
  b.append(pitch)
  b.oncontextmenu=e=>e.preventDefault()
  // Assistive activation can send a click without pointer or key events.
  b.onclick=e=>{
    if(e.detail!==0)return
    down('activation',midi,string)
    release('activation')
  }
  $(parent).append(b)
  if(parent==='melody')(pads[midi]??=[]).push(buttons.length)
  else (string===undefined?pianoKeys:stringKeys[string])[midi]=buttons.length
  buttons.push(b)
  return b
}
for(let i=3;i>=0;i--){
  for(let stop=0;stop<=12;stop++){
    const b=makeKey('board',roots[i]+stop,i)
    if(!stop){b.classList.add('open');b.firstChild.textContent=label(roots[i])}
    b.style.setProperty('--gauge',(3-.6*i)+'px')
  }
}
let white=0
for(let i=0;i<=33;i++){
  const b=makeKey('keys',55+i)
  // Twenty naturals. On a phone fold between B4 and C5, where
  // no black key straddles the split. Keep tab order ascending.
  if(white>=10)b.classList.add('upper')
  if(b.classList.contains('sharp')){
    b.style.setProperty('--column',white)
    b.style.setProperty('--half',white%10)
  }
  else white++
  const k=document.createElement('kbd')
  k.textContent=i===12?',Q':codes[i+(i>12?1:0)]
  b.append(k)
}
for(const octave of [1,0]){
  for(const offset of [0,2,4,5,7,9,11,12]){
    const midi=55+octave*12+offset
    const b=makeKey('melody',midi)
    b.firstChild.textContent=label(midi)
    b.classList.toggle('tonic',offset%12===0)
    const key=document.createElement('kbd')
    key.textContent=codes[octave*13+offset]
    b.append(key)
  }
}

let context,node,opening,analyser,samples,roomTimer,ready=false,sliding=false,latest=0
const playing=new Map()
const message=(s,fail=false)=>{$('message').textContent=s;$('message').classList.toggle('error',fail)}
const touch=matchMedia('(pointer: coarse)')
if(touch.matches)message('Tap a note or hear all seven strokes. Start at low volume.')
function bytes(id){
  const encoded=$(id).textContent.trim()
  if(Uint8Array.fromBase64)return Uint8Array.fromBase64(encoded)
  const raw=atob(encoded),data=new Uint8Array(raw.length)
  for(let i=0;i<raw.length;i++)data[i]=raw.charCodeAt(i)
  return data
}
const binary=bytes('wasm')
// The hosted page keeps its two large parts beside it, so the keys work
// before either has arrived. A saved page carries both inside.
const beside=id=>$(id).dataset.src&&new URL($(id).dataset.src,document.baseURI).href
let soundModel
function loadModel(){
  return soundModel??=(async()=>{
    const url=beside('model')
    if(!url)return bytes('model')
    // A lost line is waited out. The file's name carries its digest.
    return line.insistOn(url,async file=>{
      if(!url.includes('-'+(await line.sha256(file)).slice(0,12)+'.'))throw Error('The strings and room arrived damaged.')
      return new Uint8Array(file)
    })
  })().catch(error=>{soundModel=undefined;throw error})
}
let lost=false
function sayPreparing(){
  message(lost?'The connection was lost. The violin will be ready as soon as it is back.':'Preparing strings and room…')
}
line.onLine(gone=>{
  lost=gone
  // A tap must not sound long after it was made.
  if(lost)startupTaps.clear()
  if(opening&&!ready)sayPreparing()
})
// Have the first note ready, except where the download may cost money.
if(!touch.matches&&!navigator.connection?.saveData)loadModel().catch(()=>{})
const startupTaps=new Map()
const post=m=>node.port.postMessage(m)
let shownDynamics,shownPressure,shownVibrato
function bowCommand(){
  const [level,pressure,vibrato]=sliders.map(s=>Number(s.value)/100)
  const bow={level,pressure,vibrato}
  const gesture=player?violinMidi.bowGesture(bow,player):bow
  const station=gesture.station||(automatic?0:Number(contactPoint.value)/1000)
  return {type:'controls',...violinMidi.bowStroke(stroke,Number(tremoloRate.value),player),
    ...gesture,station:physical?station:0}
}
function showPerformer(){
  const request=melody&&physical&&player
  const gesture=request?.legato?' · Legato':request?.tremolo?
    ' · Tremolo '+bowCommand().rate.toFixed(1)+'/s':''
  $('performer').textContent=midiDevice+gesture
}
function options(){
  const [d,p,v]=sliders.map(s=>Number(s.value))
  if(d!==shownDynamics){
    $('dval').textContent=d+'%'
    $('melody').style.setProperty('--draw',d+'%')
    shownDynamics=d
  }
  if(p!==shownPressure){$('pval').textContent=p+'%';shownPressure=p}
  if(v!==shownVibrato){$('vval').textContent=v+'%';shownVibrato=v}
  if(ready)post(bowCommand())
}
function showRate(){
  const value=tremoloRate.value
  $('tremoloValue').textContent=value+' / s'
  tremoloRate.setAttribute('aria-valuetext',value+' strokes per second')
}
let pressed,litStrings
function showNotes(){
  const notes=[], next=new Set()
  let mask=0
  for(const [string,{midi}] of playing){
    mask|=1<<string
    notes.push(label(midi))
    const stop=stringKeys[string][midi]
    if(stop!==undefined)next.add(stop)
    // Two strings can sound the same key.
    if(pianoKeys[midi]!==undefined)next.add(pianoKeys[midi])
    if(pads[midi])for(const id of pads[midi])next.add(id)
  }
  const unison=notes.length===2&&notes[0]===notes[1]
  $('heard').textContent=unison?notes[0]+' × 2':notes.length?notes.join(' · '):'—'
  // Initialize aria-pressed on first display, then paint only changes in DOM order.
  const changed=[]
  if(pressed){
    for(const i of pressed)if(!next.has(i))changed.push(i)
    for(const i of next)if(!pressed.has(i))changed.push(i)
    changed.sort((a,b)=>a-b)
  }
  for(const i of pressed?changed:buttons.keys()){
    const b=buttons[i],active=next.has(i)
    b.classList.toggle('down',active)
    b.setAttribute('aria-pressed',String(active))
  }
  pressed=next
  $('where').textContent=notes.length===2?
    [...playing.keys()].sort().map(i=>'GDAE'[i]).join(' + ')+' · '+(unison?'Unison':'Double stop'):
    notes.length?label(roots[latest])+' string · '+playing.get(latest).stop.toFixed(1)+' st':'Four strings · G D A E'
  const changedStrings=litStrings===undefined?0b1111:litStrings^mask
  for(let i=0;i<4;i++){
    const bit=1<<i
    if(!(changedStrings&bit))continue
    strings[i].setAttribute('stroke',mask&bit?'#97fff3':'#ffe1ad')
    if(!(mask&bit))dots[i].setAttribute('opacity','0')
    numbers[i].textContent=''
  }
  litStrings=mask
}
function sync(interruptedString,returning=false,restrike,moving,releaseFrames=0){
  const next=new Map()
  for(const h of held.values()){
    if(melody)next.clear()
    next.set(h.string,h)
    latest=h.string
  }
  // A controller still owns its key while a typing finger borrows the
  // bow. Restore its expression with the key, including on another wire.
  const lead=next.get(latest)
  const conductor=String(lead?.id).startsWith('midi/')?midiPlayer:undefined
  // On the last lift the half-finished stroke still needs its velocity.
  // The next key or an explicit stop will supply the next bow command.
  if(lead&&conductor!==player){player=conductor;if(!melody)options()}
  $('performer').hidden=!lead||!player||!midiDevice
  if(lead&&player&&midiDevice)showPerformer()
  for(let i=0;i<4;i++){
    const old=playing.get(i),h=next.get(i)
    if(h===old)continue
    if(h)playing.set(i,h)
    else playing.delete(i)
    // The worklet changes strings atomically in Melody. Sending the
    // release separately could insert an unwanted attack between keys.
    if(melody&&!h&&next.size)continue
    const m={type:'note',string:i,stop:h?.stop||0,effort:h?.weight||0,solo:melody,
      // Within one key, a new stop is the same fingertip on the move.
      slide:!!old&&(sliding||(!!h&&old.id===h.id&&old.midi===h.midi))}
    if(melody&&returning&&h)m.restore=true
    if(i===interruptedString||(melody&&returning&&interruptedString!==undefined))m.interrupted=true
    if(old&&h&&old.id!==h.id){
      // A different key is taking over the same string. Distinguish a new
      // press from returning to a key underneath the one just released.
      if(held.get(old.id)===old){
        m.attack=true
        if(old.midi===h.midi)m.restrike=true
      }
      else m.restore=true
    }
    // The pedal can hold an older pitch under a different sounding note.
    // Match the new strike once, never a later bend of that finger.
    if(h&&h.id===restrike)m.restrike=true
    if(h&&h.id===moving)m.motion=true
    if(melody&&h)m.bow=bowCommand()
    if(!h&&releaseFrames)m.releaseFrames=releaseFrames
    if(ready)post(m)
  }
  showNotes()
}
function release(id,cancelled=false,releaseFrames=0){
  swipes.delete(id)
  const h=held.get(id)
  if(!h)return
  held.delete(id)
  // Only a completed tap needs replay. Moving across a row or cancelling
  // a touch during startup must not add a second bow to the first chord.
  // Melody has one voice. Releasing an underlying key on a different
  // string must not replace the most recent completed tap.
  if(!ready&&!lost&&!cancelled&&playing.get(h.string)===h&&!(melody?startupTaps.size:startupTaps.has(h.string))){
    startupTaps.set(h.string,{...h,bow:melody?bowCommand():undefined})
  }
  sync(cancelled?h.string:undefined,true,undefined,undefined,releaseFrames)
}
function stop(){
  finishPhrase()
  ports?.reset()
  player=midiPlayer=midiDevice=undefined
  $('performer').hidden=true
  swipes.clear()
  startupTaps.clear()
  held.clear()
  expression=undefined
  $('gesture').hidden=true
  if(ready)post({type:'stop'})
  options()
  playing.clear()
  showNotes()
}
function checkClosed(){
  // A new gesture can arrive before the old context's statechange event.
  if(context?.state==='closed')fail(Error('Audio closed. Play a note to restart.'))
}
// D minor. Each attack uses the same finger and bow commands as the keys.
const soloStudy=[
  // D minor. Start further from the bridge, then carry A towards the bridge.
  // MIDI note, ms, lane, stroke, draw, pressure, wrist, contact (mm).
  // A double stop adds the other pitch and its string to the same stroke.
  [62,425,0,'detache',.62,.98,.78,32,65,1],[65,387,1,'detache',.56,.94,.69,29],
  [69,560,1,'detache',.73,1,.91,24,69,2],[0,67],
  [74,352,2,'martele',.67,1.06,.51,23],[73,275,2,'detache',.54,1,.54,25],
  [74,629,2,'legato',.58,.95,.87,28],[0,114],
  // A gentler answering pair on a continuing bow.
  [72,345,2,'detache',.42,.92,.47,35],[70,310,2,'portato',.51,1,.87,30],
  [69,290,2,'portato',.56,.95,.67,30],[67,540,1,'detache',.41,.87,.69,34],[0,121],
  // Three stopped bows and four rebounds on the same string.
  [65,282,1,'staccato',.66,1,.58],[69,241,1,'staccato',.52,.91,.37],
  [67,262,1,'staccato',.60,1,.48],[0,86],
  [65,226,1,'spiccato',.61,1.17,.32,28],[64,199,1,'spiccato',.68,1.16,.32,27],
  [65,196,1,'spiccato',.56,1.24,.3,28],[67,223,1,'spiccato',.68,1.12,.39,27],[0,83],
  // Tremolo on the leading note, a long resolution, then a D low on G.
  [69,281,1,'martele',.55,1.07,.59,25],[0,48],[73,961,2,'tremolo',.67,1,.64,25],
  [74,549,2,'legato',.49,1.03,.92,24,65,1],[69,354,2,'detache',.48,.98,.55,27],
  [65,423,1,'legato',.43,.96,.77,29],[0,97],[62,923,0,'detache',.39,.91,.8,33,62,1]
].map(([midi,ms,string=0,stroke,level,pressure,vibrato,mm=0,other,lane])=>({
  midi,frames:ms*48,string,stop:midi?midi-roots[string]:0,
  effort:1,solo:true,attack:true,slide:false,
  pair:other?{midi:other,string:lane,stop:other-roots[lane],effort:1,motion:true}:undefined,
  bow:midi?{stroke,level,pressure,vibrato,station:mm/1000,rate:9}:undefined
}))
// MIDI pitch, milliseconds, optional string index. Take D on G and
// A on D so the player can rock a fingertip on both sustained notes.
// Give the arm a lift before each new draw, preserving the beat.
const exercise=[
  [59,363],[62,327,0],[0,36],[67,697],[0,76],
  [69,338,1],[71,316,1],[0,42],[69,672,1],[0,60],
  [67,526],[66,185],[64,372],[0,38],
  [62,490,0],[59,357],[57,311],[0,51],[55,1075]
].map(([midi,ms,string=roots.findLastIndex(root=>root<=midi)])=>{
  return {midi,string,stop:midi?midi-roots[string]:0,frames:ms*48,
    effort:1,solo:true,attack:true,slide:false}
})
function finishPhrase(){
  if(!demonstrating)return
  const tour=demonstrating===soloStudy
  const button=tour?$('tour'):$('example')
  demonstrating=undefined
  button.textContent=tour?'▶ Hear seven strokes':'Play a phrase'
  button.setAttribute('aria-pressed','false')
  if(tour){
    options()
    $('guide').hidden=false
    $('nowBowing').hidden=true
    for(const b of strokes)b.setAttribute('aria-pressed',String(b.dataset.stroke===stroke))
  }
}
function stopPhrase(){
  finishPhrase()
  if(ready)post({type:'stop'})
  playing.clear()
  showNotes()
}
function showStep(index){
  const note=demonstrating[index]
  playing.clear()
  if(!note)finishPhrase()
  else if(note.midi){
    latest=note.string
    playing.set(latest,note)
    if(note.pair)playing.set(note.pair.string,note.pair)
    if(note.bow){
      const caption=$('nowBowing')
      for(const b of strokes){
        const active=b.dataset.stroke===note.bow.stroke
        b.setAttribute('aria-pressed',String(active))
        if(active){
          const detail=document.createElement('small')
          const lanes=note.pair?'GDAE'[latest]+' + '+'GDAE'[note.pair.string]:'GDAE'[latest]+' string'
          detail.textContent=lanes+' · '+Math.round(100*note.bow.level)+'% draw'
          caption.replaceChildren(b.textContent,detail)
        }
      }
      $('guide').hidden=true
      caption.hidden=false
    }
  }
  showNotes()
}
async function playStudy(notes,button){
  checkClosed()
  if(demonstrating===notes){stop();return}
  stop()
  const serial=++phraseId
  demonstrating=notes
  button.textContent=notes===soloStudy?'■ Stop study':'Stop phrase'
  button.setAttribute('aria-pressed','true')
  await enable()
  if(serial===phraseId&&demonstrating&&ready)post({type:'phrase',serial,notes})
}
$('example').onclick=()=>playStudy(exercise,$('example'))
$('tour').onclick=()=>playStudy(soloStudy,$('tour'))
function fingering(id,midi,lower=false){
  const allowed=[3,2,1,0].filter(i=>midi>=roots[i]&&midi<=roots[i]+12)
  if(lower)allowed.reverse()
  if(melody)return allowed[0]
  const busy=new Set(Array.from(held).filter(([k])=>id!==k).map(([,h])=>h.string))
  return allowed.find(i=>!busy.has(i))??allowed[0]
}
function down(id,midi,explicit,stop,weight=1,lower=false,again=false){
  checkClosed()
  if(demonstrating)stopPhrase()
  let string=explicit
  const last=held.get(id)
  if(string===undefined){
    // Motion within one piano key must not reassign a sustained note
    // when a different finger frees up another string.
    if(last?.midi===midi&&last.weight===weight)return
    string=fingering(id,midi,lower)
  }
  stop=stop??midi-roots[string]
  if(last?.string===string&&last.stop===stop&&last.weight===weight)return
  if(!ready){
    if(melody)startupTaps.clear()
    else startupTaps.delete(string)
  }
  held.delete(id)
  held.set(id,{id,string,stop,midi,weight})
  // The same finger crossed strings. Lift the old bow at once, so a
  // sweep cannot turn into a chord of minimum-duration taps.
  sync(last?.string!==string?last?.string:undefined,false,again?id:undefined,
    last&&(sliding||last.midi===midi)?id:undefined)
  if(!ready||context.state!=='running')enable()
}
// A bent key keeps its string while the pitch stays on it. Bending below
// an open string takes the string underneath, as a player must.
function place(midi,bend,string,id){
  const pitch=Math.max(roots[0],Math.min(roots[3]+12,midi+bend))
  if(string===undefined||pitch<roots[string]-.2||pitch>roots[string]+12)string=fingering(id,pitch)
  return {string,stop:Math.max(0,Math.min(12,pitch-roots[string]))}
}
function awake(){
  if(document.hidden)return false
  if(context?.state==='running'||navigator.userActivation?.hasBeenActive!==false)return true
  message('Click or tap the page once so the browser allows sound, then play.')
  return false
}
function listen(){
  if(ports)return
  offerMidi=false
  $('midi').textContent='Disconnect MIDI'
  $('ports').hidden=false
  ports=violinMidi.connect({
    available:awake,
    outside(device,midi){
      const choice=strokes[midi-firstSwitch]
      if(physical&&melody&&choice){
        articulation(choice.dataset.stroke)
        message(device+' · '+label(midi)+' · '+choice.textContent+' on the next note')
      }else message(label(midi)+' is outside this violin’s G3 to E6 · '+device)
    },
    bow(expression,device,changingKey){
      midiPlayer=expression
      midiDevice=device
      if(player&&held.size&&!changingKey){
        player=expression
        showPerformer()
        options()
      }
    },
    press(id,midi,bend,again){
      const {string,stop}=place(midi,bend,held.get(again)?.string,id)
      down(id,midi,string,stop,1,false,!!again)
      if(again)release(again)
    },
    bend(id,semitones){
      const h=held.get(id)
      if(!h)return
      const {string,stop}=place(h.midi,semitones,h.string,id)
      if(string===h.string&&stop===h.stop)return
      // Keep its age. Bending an older key must not take the bow from the newest.
      held.set(id,{...h,string,stop})
      sync(string===h.string?undefined:h.string,false,undefined,id)
    },
    lift:release
  },(text,denied,inputs)=>{
    $('ports').textContent='MIDI · '+text
    $('articulation').toggleAttribute('data-midi',!!inputs?.length)
    if(denied)unplug(text)
  })
}
function unplug(text){
  ports?.dispose()
  ports=undefined
  $('articulation').removeAttribute('data-midi')
  $('midi').textContent='Connect MIDI'
  $('ports').textContent='MIDI · '+text
}
function fail(error){
  ready=false
  stop()
  const old=context
  context=node=opening=analyser=samples=undefined
  resetMeters()
  if(old && old.state!=='closed')old.close().catch(()=>{})
  $('start').textContent='Retry sound'
  $('start').disabled=false
  $('start').classList.remove('on')
  message('Audio unavailable. '+error.message,true)
}
async function boot(ctx){
  // A file: page has an opaque origin. Use a data module so the browser
  // can load the worklet even with file-to-file access disabled.
  const url='data:text/javascript;charset=utf-8,'+encodeURIComponent($('worklet').textContent)
  if(!ctx.audioWorklet)throw Error('AudioWorklet is unavailable. Try a secure browser window.')
  const [model,module]=await Promise.all([loadModel(),WebAssembly.compile(binary),ctx.audioWorklet.addModule(url)])
  if(ctx!==context)return
  const card=model.slice(0,setup.cardBytes)
  const unit=new AudioWorkletNode(ctx,'moving-contact',{numberOfInputs:0,numberOfOutputs:8,
    outputChannelCount:Array(8).fill(1),
    processorOptions:{module,card,ringFrames:setup.ringFrames,grip:setup.grip,crossing:setup.crossing,suspension:setup.suspension}})
  const mix=ctx.createGain()
  mix.gain.value=.5
  const kernels=new Float32Array(model.buffer,setup.cardBytes)
  for(let i=0;i<8;i++){
    const path=ctx.createConvolver(),ir=ctx.createBuffer(2,48000,48000)
    path.normalize=false
    for(let c=0;c<2;c++){
      const offset=(2*i+c)*48000
      ir.copyToChannel(kernels.subarray(offset,offset+48000),c)
    }
    path.buffer=ir
    unit.connect(path,i)
    path.connect(mix)
  }
  const tap=ctx.createChannelSplitter(2)
  analyser=ctx.createAnalyser()
  analyser.fftSize=1024
  samples=new Float32Array(1024)
  mix.connect(tap)
  tap.connect(analyser,0)
  // Keep both channels on a pulled path even on WebKit.
  const stereo=ctx.createChannelMerger(2)
  analyser.connect(stereo,0,0)
  tap.connect(stereo,1,1)
  stereo.connect(ctx.destination)
  // Start the timeout only once the graph exists. A failed connection
  // must not leave a second, unobserved rejection behind.
  await new Promise((resolve,reject)=>{
    const timer=setTimeout(()=>reject(Error('Timed out starting the bow.')),8000)
    unit.onprocessorerror=()=>{clearTimeout(timer);reject(Error('The bow processor failed to start.'))}
    unit.port.onmessage=({data})=>{if(data==='ready'){clearTimeout(timer);resolve()}}
  })
  if(ctx!==context)return
  node=unit
  unit.onprocessorerror=()=>{if(node===unit)fail(Error('The audio processor stopped.'))}
  unit.port.onmessage=({data})=>{
    if(node!==unit)return
    if(data==='fault'){fail(Error('The bow went out of range.'));return}
    if(data.type==='phraseStep'){
      if(demonstrating&&data.serial===phraseId)showStep(data.index)
      return
    }
    if(data==='sleep'){
      resetMeters()
      // The bridge is asleep. Only the one-second room response is left.
      const end=ctx.currentTime+1+samples.length/ctx.sampleRate
      function ring(){
        if(ctx.state!=='running'||node!==unit)return
        trace()
        if(ctx.currentTime<end)roomTimer=setTimeout(ring,1000/30)
        else roomTimer=undefined
      }
      ring()
      return
    }
    if(!(data instanceof Float32Array))return
    if(roomTimer!==undefined){clearTimeout(roomTimer);roomTimer=undefined}
    try{
      if(ctx.state==='running'){
        if(physical)drawStrokes(data)
        probes(data.subarray(0,168))
      }
    }
    finally{unit.port.postMessage(data,[data.buffer])}
  }
}
function enable(){
  checkClosed()
  // A permission prompt can steal the first key-up. Only the Connect
  // MIDI button may request a grant. Existing grants reconnect at load.
  if(opening){
    if(context.state!=='running')context.resume().catch(()=>{})
    return opening
  }
  try{
    if(!context){
      // This is music the listener has chosen to play. Ask Safari for
      // the media channel only on a sound gesture, never on page load.
      try{
        if(touch.matches&&navigator.audioSession?.type==='auto')navigator.audioSession.type='playback'
      }catch{/* The browser may only support its default audio session. */}
      context=new AudioContext({sampleRate:48000,latencyHint:'interactive'})
    }
    const ctx=context
    ctx.onstatechange=()=>{
      if(ctx!==context)return
      if(ctx.state==='closed'){checkClosed();return}
      if(!ready)return
      const running=ctx.state==='running'
      $('start').disabled=running
      $('start').textContent=running?'Sound on':'Resume sound'
      $('start').classList.toggle('on',running)
      if(!running){stop();resetMeters()}
    }
    const awake=ctx.resume()
    if(!ready)sayPreparing()
    opening=Promise.all([awake,ready?null:boot(ctx)]).then(()=>{
      if(ctx!==context)return
      if(ctx.state!=='running'){
        // An interruption while building the room must not queue a late attack.
        fail(Error('Audio was interrupted. Play a note to restart.'))
        return
      }
      if(!ready){
        ready=true
        playerOptions()
        options()
        // Replay one tap in Melody, or one per string. Then sync sends its
        // release or restores the key still underneath on the audio clock.
        playing.clear()
        for(const [i,h] of startupTaps){
          post({type:'note',string:i,stop:h.stop,effort:h.weight,slide:false,solo:melody,bow:h.bow})
          playing.set(i,h)
        }
        const replayed=startupTaps.size>0
        startupTaps.clear()
        sync(undefined,replayed)
      }
      $('start').textContent='Sound on'
      $('start').disabled=true
      $('start').classList.add('on')
      readyMessage()
      opening=undefined
    }).catch(error=>{if(ctx===context)fail(error)})
    return opening
  }catch(e){fail(e)}
}
function resetMeters(){
  drawStrokes()
  showDistance(+contactPoint.value)
  if(physical)study(rest)
  for(let i=0;i<4;i++){
    dots[i].setAttribute('opacity','0')
    numbers[i].textContent=''
  }
  clearTimeout(roomTimer)
  roomTimer=undefined
  $('bowWay').textContent='Bow speed'
  $('speed').textContent='0.00 m/s'
  $('load').textContent='0.00 N'
  $('heat').textContent='0.0 K'
  placeBow(rest,0)
  updateStage(rest,0,0)
  $('bow').setAttribute('opacity',.66)
  traceSamples=undefined
  trace(false)
}
function drawStrokes(data){
  if(data){
    pulls.set(data.subarray(1160))
    pullStart=data[1159]
  }else{
    pulls.fill(0)
    pullStart=0
  }
  const c=$('draws'),g=c.getContext('2d'),h=c.height,w=c.width
  g.clearRect(0,0,w,h)
  g.fillStyle='#294048'
  g.fillRect(0,h/2-1,w,2)
  for(let i=1;i<4;i++)g.fillRect(i*w/4,6,2,h-12)
  if(!data)return
  const path=data.subarray(168,918),step=2*w/path.length
  for(let x=0,j=data[79];x<w;x+=step,j=(j+2)%path.length){
    const speed=path[j],load=path[j+1]
    if(load<.01)continue
    const size=2+16*load/2.3
    g.fillStyle=speed>=0?mint:gold
    g.fillRect(x,h/2-54*speed-size/2,step,size)
  }
  if(!$('flightStudy').hidden)drawFlight(data.subarray(918,1159))
}
function drawFlight(samples){
  const c=$('flightPlot'),g=c.getContext('2d'),h=c.height,w=c.width
  g.clearRect(0,0,w,h)
  g.fillStyle='#304954'
  g.fillRect(0,h/2-1,w,2)
  for(let i=1;i<8;i++)g.fillRect(i*w/8-1,6,2,h-12)
  const count=samples?.[0]||0
  let air=0,peak=0,dwell=0,up=false
  for(let i=0;i<count;i++){
    const gap=samples[i*2+1],force=samples[i*2+2]
    air=Math.max(air,gap)
    peak=Math.max(peak,force)
    if(force>0)dwell++
    else if(dwell&&gap>0)up=true
  }
  // Separate scales, common zero. Keep both fixed until a peak
  // exceeds the range. The measurements below give their SI values.
  const step=w/120
  for(let i=0;i<count;i++){
    g.fillStyle=mint
    g.fillRect(i*step,h/2,step,-.46*h*samples[2*i+1]/Math.max(.005,air))
    g.fillStyle=gold
    g.fillRect(i*step,h/2,step,.46*h*samples[2*i+2]/Math.max(2.3,peak))
  }
  $('airPeak').textContent=count?(air*1000).toFixed(1)+' mm':'—'
  $('impact').textContent=count?peak.toFixed(2)+' N':'—'
  $('dwell').textContent=count?Math.round(dwell*128/48)+' ms':'—'
  $('rebound').textContent=up?'Rebounded':dwell?'On string':count?'In flight':'Tap a note'
}
function placeBow(p,lane){
  // Travel measures the distance from the frog to the string. As it
  // increases, the frog moves away from the fixed contact point.
  const k=7*lane,station=xString(lane,p[k+4]/lengths[lane])
  const index=physical?p[33]:lane,lo=Math.min(2,Math.floor(index))
  const y0=yString(lo,station)
  const y=y0+(index-lo)*(yString(lo+1,station)-y0)
  // A roll pivots the shared ribbon around the centre of the four
  // strings. Only the independent draws travel relative to one wire.
  const centre=physical?(yString(0,station)+yString(3,station))*.5:y
  const offset=centre+(p[k+3]-.325)*1000
  $('bow').setAttribute('transform','rotate(.573 '+station+' '+y+') translate('+(station+83)+' '+offset+')')
}
function probes(p){
  if(physical)study(p)
  const bowed=physical?p[34]:0
  const lane=bowed&&!(bowed&(1<<latest))?31-Math.clz32(bowed):latest
  const k=7*lane
  const active=p[k+2]>.001
  const lifted=physical&&p[80]>0
  if(physical&&p[k+4]>0&&(active||lifted))showDistance(1000*p[k+4])
  $('bowWay').textContent=lifted?'In flight':!active?'Bow speed':Math.abs(p[k+1])<.01?'On string':p[k+1]>0?'To tip':'To frog'
  $('speed').textContent=(active||lifted?Math.abs(p[k+1]):0).toFixed(2)+' m/s'
  $('load').textContent=p[k+2].toFixed(2)+' N'
  $('heat').textContent=p[k+5].toFixed(1)+' K'
  let stops=0
  for(let i=0;i<4;i++){
    if(physical){
      const finger=fingerNames.findIndex((_,f)=>p[36+10*f]&(1<<i))
      const down=finger>=0&&p[42+10*finger]>0
      dots[i].setAttribute('opacity',down?'1':'0')
      numbers[i].textContent=down?String(finger+1):''
      if(!down)continue
    }else{
      if(!playing.has(i))continue
      const down=p[7*i]<.9999
      dots[i].setAttribute('opacity',down?'1':'0')
      if(!down)continue
    }
    stops|=1<<i
    const x=xString(i,p[7*i])
    dots[i].setAttribute('cx',x)
    dots[i].setAttribute('cy',yString(i,x))
    numbers[i].setAttribute('x',x)
    numbers[i].setAttribute('y',yString(i,x)+2.7)
  }
  placeBow(p,lane)
  updateStage(p,lane,stops)
  $('bow').setAttribute('opacity',active?1:.66)
  trace()
}
const scope=$('trace')
let scopeWidth,scopeHeight,traceSamples
function measureTrace(){
  scopeWidth=scope.clientWidth
  scopeHeight=scope.clientHeight
}
// Mobile meter columns can resize the scope as their text changes. Repaint
// before display with the same samples, without forcing layout on every probe.
const scopeObserver=typeof ResizeObserver==='function'?new ResizeObserver(()=>{
  const w=scopeWidth,h=scopeHeight
  measureTrace()
  if(w!==scopeWidth||h!==scopeHeight)trace(false)
}):null
function trace(sample=true){
  const c=scope,g=c.getContext('2d'),scale=Math.min(2*devicePixelRatio,3)
  if(!scopeObserver||!scopeWidth||!scopeHeight)measureTrace()
  const w=Math.round(scopeWidth*scale),h=Math.round(scopeHeight*scale)
  if(!w||!h)return
  if(w!==c.width||h!==c.height){c.width=w;c.height=h}
  g.clearRect(0,0,w,h)
  g.beginPath()
  g.moveTo(0,h/2)
  g.strokeStyle='#8fe8d6'
  g.lineWidth=1.2*scale
  g.lineJoin='round'
  if(sample){
    traceSamples=analyser&&(!context||context.state==='running')?samples:undefined
    if(traceSamples)analyser.getFloatTimeDomainData(traceSamples)
  }
  if(traceSamples){
    for(let i=0;i<traceSamples.length;i++)g.lineTo(w*i/1024,h*(.5-Math.max(-.5,Math.min(.5,traceSamples[i]*3))))
  }else g.lineTo(w,h/2)
  g.stroke()
}

for(const area of [$('board'),$('keys'),$('melody')]){
  function touch(e){
    const gesture=swipes.get(e.pointerId)
    if(gesture){
      // Lock the octave on first contact. Moving vertically controls
      // the draw, so a swell cannot unintentionally jump an octave.
      const r=area.getBoundingClientRect()
      const column=Math.min(7,Math.max(0,Math.floor(8*(e.clientX-r.left)/r.width)))
      const b=area.children[gesture.row*8+column]
      down(e.pointerId,+b.dataset.midi)
      const value=Math.min(100,Math.max(0,Math.round(gesture.d+100*(gesture.y-e.clientY)/r.height)))
      if(+sliders[0].value!==value){
        sliders[0].value=value
        options()
      }
      return
    }
    const b=document.elementFromPoint(e.clientX,e.clientY)?.closest('button')
    if(!b||b.parentElement!==area)return
    const midi=Number(b.dataset.midi),s=b.dataset.string
    let semis
    if(s!==undefined && sliding){
      const box=b.getBoundingClientRect()
      semis=Math.max(0,Math.min(12,midi-roots[s]+(e.clientX-box.left)/box.width-.5))
    }
    down(e.pointerId,midi,s===undefined?undefined:Number(s),semis)
  }
  area.onpointerdown=e=>{
    if(e.button!==0)return
    const target=document.elementFromPoint(e.clientX,e.clientY)?.closest('button')
    if(target?.parentElement!==area)return
    e.preventDefault()
    area.setPointerCapture(e.pointerId)
    if(area===$('melody')){
      const row=Math.floor(Array.prototype.indexOf.call(area.children,target)/8)
      swipes.set(e.pointerId,{row,y:e.clientY,d:+sliders[0].value})
    }
    touch(e)
  }
  area.onpointermove=e=>{if(held.has(e.pointerId)&&area.hasPointerCapture(e.pointerId))touch(e)}
  area.onpointerup=e=>{
    if(opening)enable()
    release(e.pointerId)
  }
  area.onpointercancel=area.onlostpointercapture=e=>{
    if(e.type==='pointercancel'||e.target===area)release(e.pointerId,true)
  }
  area.onkeydown=e=>{
    if(e.code!=='Space'&&e.code!=='Enter'&&e.code!=='NumpadEnter')return
    e.preventDefault()
    const b=e.target,s=b.dataset.string
    if(!e.repeat)down(e.code,Number(b.dataset.midi),s===undefined?undefined:Number(s))
  }
}
function readyMessage(){
  const join=physical?' '+hints[stroke]:''
  if(touch.matches){
    message(melody?'Hold a note below to draw the bow.'+join:'Hold G3 and D4 together for an open fifth.')
    return
  }
  message(melody?'Ready · Play Z X C V B N K then comma.'+join:'Ready · Try Z and B together for an open fifth.')
}
function instructions(){
  $('tour').hidden=!melody||!physical
  $('contactControl').hidden=!physical
  $('articulation').hidden=!melody||!physical
  tremoloRate.parentElement.hidden=!melody||!physical||stroke!=='tremolo'
  $('flightStudy').hidden=!melody||!physical||stroke!=='spiccato'
  if(!$('flightStudy').hidden)drawFlight()
  $('strokeHint').textContent=(physical?hints[stroke]:'Independent draws.')+' Play any note to take over.'
  $('handGuide').hidden=!physical
  $('soloGuide').hidden=!melody
  $('pairGuide').hidden=melody
  $('independentGuide').hidden=physical
  if(ready)readyMessage()
}
function articulation(name){
  if(demonstrating===soloStudy)stopPhrase()
  stroke=name
  for(const button of strokes)button.setAttribute('aria-pressed',String(button.dataset.stroke===name))
  instructions()
  options()
}
for(const button of strokes)button.onclick=()=>articulation(button.dataset.stroke)
function toggle(view){
  stop()
  const keyboard=view==='keys'
  const pads=view==='melody'
  $('voices').hidden=pads
  melody=pads||$('solo').getAttribute('aria-pressed')==='true'
  $('showStrings').setAttribute('aria-pressed',String(view==='board'))
  $('showKeys').setAttribute('aria-pressed',String(keyboard))
  $('showMelody').setAttribute('aria-pressed',String(pads))
  $('board').hidden=view!=='board'
  $('keys').hidden=!keyboard
  $('melody').hidden=$('lesson').hidden=!pads
  $('layoutName').textContent=pads?'G major':keyboard?'Keyboard':'Fingerboard'
  const surface=keyboard?(touch.matches?'Slide across the keys.':'White keys follow the letter rows.'):'Hold a note and drag along its string.'
  const playing=melody?'Overlap notes to play one line.':'Hold two notes to play a pair.'
  $('tip').textContent=pads?'Slide across a row to play. Drag up for a faster bow, down for a slower one.':surface+' '+playing
  instructions()
}
for(const button of $('voices').children)button.onclick=()=>{
  if(button.getAttribute('aria-pressed')==='true')return
  for(const b of $('voices').children)b.setAttribute('aria-pressed',String(b===button))
  toggle($('keys').hidden?'board':'keys')
}
$('showStrings').onclick=()=>toggle('board')
$('showKeys').onclick=()=>toggle('keys')
$('showMelody').onclick=()=>toggle('melody')
function slide(on){
  sliding=on
  $('glide').setAttribute('aria-pressed',String(on))
  $('glide').textContent=on?'On':'Off'
}
$('glide').onclick=()=>slide(!sliding)
// Adjust both bow controls with a second finger while the first plays.
// Relative travel preserves the current effort at the start of each drag.
const surface=$('picture')
surface.onpointerdown=e=>{
  if(e.button!==0||expression||!instrument.hidden)return
  e.preventDefault()
  surface.setPointerCapture(e.pointerId)
  expression={id:e.pointerId,x:e.clientX,y:e.clientY,d:+sliders[0].value,p:+sliders[1].value}
  $('gesture').hidden=false
  surface.onpointermove(e)
}
surface.onpointermove=e=>{
  const start=expression
  if(!start||start.id!==e.pointerId)return
  const r=surface.getBoundingClientRect()
  sliders[0].value=Math.round(start.d+140*(e.clientX-start.x)/r.width)
  sliders[1].value=Math.round(start.p+75*(start.y-e.clientY)/r.height)
  $('gesture').style.left=Math.min(r.width,Math.max(0,e.clientX-r.left))+'px'
  $('gesture').style.top=Math.min(r.height,Math.max(0,e.clientY-r.top))+'px'
  options()
}
surface.onpointerup=surface.onlostpointercapture=surface.onpointercancel=e=>{
  if(e.pointerId!==expression?.id)return
  expression=undefined
  $('gesture').hidden=true
}
$('reset').onclick=()=>{
  for(const s of [...sliders,tremoloRate,$('firm')])s.value=s.defaultValue
  chooseStation(true)
  showRate()
  playerOptions()
  slide(false)
  articulation('legato')
}
showRate()
contactPoint.oninput=()=>chooseStation(false)
autoContact.onclick=()=>chooseStation(!automatic)
tremoloRate.oninput=()=>{showRate();options()}
sliders.forEach(s=>s.oninput=options)
$('start').onclick=enable
if(offerMidi){
  $('midi').hidden=$('midiHelp').hidden=false
  $('midi').onclick=()=>{
    if(ports){unplug('Disconnected');return}
    listen()
    enable()
  }
  // A returning player needs no click to connect, only one to allow sound.
  violinMidi.midiPermission().then(state=>{
    if(!offerMidi)return
    if(state==='granted')listen()
    if(state==='denied')offerMidi=false
  })
  window.addEventListener('click',()=>{if(ports&&!ready)enable()})
}else $('noMidi').hidden=false
$('stop').onclick=stop
window.addEventListener('keydown',e=>{
  if(e.code==='Escape')stop()
  // While Command is down a Mac does not report that a letter was let go.
  if(e.key==='Meta')for(const id of [...held.keys()])if(map.has(id))release(id)
  if(e.metaKey||e.ctrlKey||e.altKey)return
  if(held.size&&e.code.startsWith('Arrow')&&!['INPUT','SELECT'].includes(e.target.tagName)){
    e.preventDefault()
    const slide=sliders[e.code==='ArrowLeft'||e.code==='ArrowRight'?0:1]
    slide.value=Number(slide.value)+(e.code==='ArrowUp'||e.code==='ArrowRight'?3:-3)
    options()
    return
  }
  if(e.repeat||!map.has(e.code))return
  e.preventDefault()
  const midi=map.get(e.code)
  down(e.code,midi,undefined,undefined,1,e.shiftKey)
})
window.addEventListener('keyup',e=>release(e.code))
window.addEventListener('blur',stop)
window.addEventListener('pagehide',stop)
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()})
window.addEventListener('resize',()=>{measureTrace();trace()})
// The worklet provides all joint angles, forces and contact states. Draw
// planar sections, with enlarged tendon and ligament widths for legibility.
let physical=true
const rest=new Float32Array(168)
rest.set(JSON.parse($('anatomy').dataset.rest),28)
rest.set(setup.limbs,84)
rest[3]=.122
rest[4]=.026
rest[80]=-1
// The worklet reuses its one transferable buffer. Copy the tiny pose and
// draw only the newest one, never blocking a packet on the renderer.
const instrument=$('instrument'),state3d=$('renderState'),pose3d=rest.slice()
const angles=document.querySelectorAll('#angles button')
const layers=document.querySelectorAll('#tissue button')
const transmissions=document.querySelectorAll('#pulls span')
$('digit').onchange=()=>requestStage()
// Follow the same loaded pad as the recital. On a stopped double
// string the pad readout is per wire. Both loads act on one digit.
function inspectDigit(p){
  const left=view===9
  const force=i=>p[left?(i===4?96:42+10*i):105+9*i]
  let digit=Number($('digit').value)
  const auto=digit<0
  if(auto){
    digit=0
    for(let i=1;i<4;i++)if(force(i)>force(digit))digit=i
  }
  const thumb=digit===4,stop=left&&!thumb
  const name=thumb?'Thumb':fingerNames[digit]
  const idle=auto&&!force(digit)
  $('bearing').textContent=idle?'No finger load':name+' · '+force(digit).toFixed(2)+' N'
  $('pulls').hidden=layer!=='tendons'
  if(layer==='tendons'){
    const labels=thumb?['Long','Short','Extend','Oppose']:['Deep','Superf.','Extend','Lumbr.']
    const first=stop?152+4*digit:left?97:106+9*digit
    transmissions.forEach((span,j)=>{
      const text=labels[j]+' '
      if(span.firstChild.data!==text)span.firstChild.data=text
      const value=idle?'—':p[first+j].toFixed(1)+' N'
      if(span.lastChild.textContent!==value)span.lastChild.textContent=value
    })
  }
  return idle?undefined:digit
}
let layer='tendons'
const guide=$('guide').textContent,tooltip=surface.title
let view=-1,renderer,preparing,drawFrame=0,lane3d=0,stops3d=0
function requestStage(){
  if(drawFrame||!renderer||view<0||document.hidden)return
  drawFrame=requestAnimationFrame(()=>{
    drawFrame=0
    const digit=view>=8?inspectDigit(pose3d):undefined
    if(view>=0)renderer.play(pose3d,lane3d,stops3d,physical,view,layer,digit)
  })
}
function updateStage(p,lane,stops){
  pose3d.set(p)
  lane3d=lane
  stops3d=stops
  requestStage()
}
async function openStage(){
  const file=beside('stageCode')
  if(file)return (await line.program(()=>import(file))).start(instrument,setup,state3d,requestStage)
  // Decode directly into a byte array. Expanding a multi-megabyte string
  // into individual JS characters needlessly spikes Safari's heap.
  const stream=new Blob([bytes('stageCode')]).stream().pipeThrough(new DecompressionStream('gzip'))
  const url=URL.createObjectURL(new Blob([await new Response(stream).arrayBuffer()],{type:'text/javascript'}))
  try{
    const module=await import(url)
    return await module.start(instrument,setup,state3d,requestStage)
  }finally{URL.revokeObjectURL(url)}
}
function showStage(){
  const visible=view>=0&&!!renderer
  instrument.hidden=!visible
  $('guide').textContent=visible?(touch.matches?'Swipe ↔ to turn · pinch to zoom':'Drag to orbit · scroll to zoom'):guide
  surface.title=visible?'Select the view again to reset the camera':tooltip
  state3d.hidden=view<0
  $('tissue').hidden=!visible||view<7
  $('followPad').hidden=view<8
  $('pulls').hidden=view<8||layer!=='tendons'
  for(const button of angles){
    button.hidden=!physical&&+button.dataset.view>=7
    button.setAttribute('aria-pressed',String(+button.dataset.view===view))
  }
  requestStage()
}
for(const button of layers)button.onclick=()=>{
  layer=button.dataset.layer
  for(const b of layers)b.setAttribute('aria-pressed',String(b===button))
  requestStage()
}
function chooseStage(next){
  if(next===view&&renderer&&next>=0)renderer.reset(next)
  view=next
  showStage()
  if(view<0||preparing||renderer)return
  state3d.textContent='Preparing 3D…'
  preparing=openStage().then(stage=>{
    renderer=stage
    showStage()
  }).catch(error=>{
    console.error(error)
    view=-1
    showStage()
    state3d.hidden=false
    state3d.textContent=error instanceof line.LineError?'The 3D view did not arrive. Choose it again to retry.'
      :'3D unavailable · Play still works'
  }).finally(()=>{preparing=undefined})
}
for(const button of angles)button.onclick=()=>chooseStage(+button.dataset.view)
document.addEventListener('visibilitychange',requestStage)
window.addEventListener('pagehide',e=>{if(!e.persisted)renderer?.dispose()})
const bones=JSON.parse($('anatomy').dataset.bones)
const fingerNames=['Index','Middle','Ring','Little']
let watching=-1
let followed=0,pullStart=0
const pulls=new Float32Array(16*375)
const seenPose=new Float32Array(rest.length)
const selectors=['Auto',...fingerNames].map((name,i)=>{
  const button=document.createElement('button')
  button.textContent=name
  button.setAttribute('aria-pressed',String(i===0))
  button.onclick=()=>{
    selectors[watching+1].setAttribute('aria-pressed','false')
    watching=i-1
    button.setAttribute('aria-pressed','true')
    study(seenPose)
  }
  $('watch').append(button)
  return button
})
const ink='#ffeacc',mint='#86e0cd',gold='#ffc17b',coral='#ff8a77',quiet='#a9bec2'
const reach=([x,y],r,t)=>[x+r*Math.cos(t),y+r*Math.sin(t)]
function section(id,h=224,font=16){
  const g=$(id).getContext('2d')
  g.setTransform(g.canvas.width/540,0,0,g.canvas.height/h,0,0)
  g.clearRect(0,0,540,h)
  g.lineCap=g.lineJoin='round'
  const path=(points,colour,width)=>{
    g.beginPath()
    for(const [x,y] of points)g.lineTo(x,y)
    g.strokeStyle=colour;g.lineWidth=width;g.stroke()
  }
  const spot=([x,y],r,c,ry=r)=>{
    g.fillStyle=c;g.beginPath();g.ellipse(x,y,r,ry,0,0,2*Math.PI);g.fill()
  }
  const label=(s,x,y,c=quiet)=>{
    g.font=font+'px ui-monospace, monospace'
    g.fillStyle=c;g.fillText(s,x,y)
  }
  return {g,path,spot,label}
}
function pullHistory(id){
  const {g,label}=section('pullHistory',148,20)
  const peaks=[0,0,0,0],n=pulls.length/16
  for(let i=4*id;i<pulls.length;i+=16){
    for(let k=0;k<4;k++)peaks[k]=Math.max(peaks[k],pulls[i+k])
  }
  const full=Math.max(2,2*Math.ceil(Math.max(...peaks)/2))
  $('pullScale').textContent=fingerNames[id]+' · 0–'+full+' N'
  const names=['Deep','Superf.','Extend','Lumbr.'],tones=[coral,gold,mint,'#edafc2']
  const left=106,right=422
  g.fillStyle='#28434b'
  for(let i=0;i<=4;i++)g.fillRect(left+(right-left)*i/4,7,1,134)
  for(let k=0;k<4;k++){
    const y=35+34*k
    label(names[k],10,y-6,tones[k])
    label(peaks[k].toFixed(2)+' N',434,y-6,ink)
    g.beginPath()
    for(let x=0,j=pullStart+4*id+k;x<n;x++,j=(j+16)%pulls.length)
      g.lineTo(left+(right-left)*x/(n-1),y-28*pulls[j]/full)
    g.strokeStyle=tones[k]
    g.lineWidth=2
    g.stroke()
    g.lineTo(right,y);g.lineTo(left,y);g.closePath()
    g.fillStyle=tones[k]+'38'
    g.fill()
  }
}
function fingerView(p,id,k){
  const {g,path,spot,label}=section('fingerStudy')
  const joints=[[57,104]],tendon=[]
  let a=0
  for(let j=0;j<3;j++){
    a+=p[k+2+j]
    const l=bones[3*id+j]*3.25
    joints.push(reach(joints[j],l,a))
    const normal=a+Math.PI/2
    tendon.push(reach(joints[j],21-j*3,normal),reach(joints[j+1],18-j*3,normal))
  }
  const [x]=joints[3]
  const deform=(p[k+8]+p[k+9])*3250
  const open=104+3.25*31,drop=3250*setup.hand.slope*p[k+1]
  const board=open+drop
  const touch=open+drop*p[k+5]
  path([[0,board+5],[338,board+5]],'#6b5142',8)
  path([[0,open],[x,touch],[338,open]],p[k+6]?gold:quiet,2.5)
  const skin=[[-27,123],...joints]
  const bottom=touch-1-3250*p[148+id]
  g.save()
  g.beginPath()
  g.rect(0,0,340,bottom)
  g.clip()
  path(skin,'#d19470',55)
  path(skin,'#523835',51)
  // Flatten the volar pad against the string as compression increases.
  spot([x,bottom-15+deform/2],25+deform*.7,'#dfa47f',16-deform/2)
  spot([x,bottom-15+deform/2],22+deform*.7,'#d58b40',13-deform/2)
  path(skin,ink,13)
  for(let j=0;j<3;j++){
    const pos=joints[j]
    spot(pos,13-j,'#dcbf98')
    spot(pos,9-j,'#654d42')
    const [u,v]=pos
    path([[u-12,v-6],[u,v+4],[u+12,v+7]],mint,4)
    path([[u-10,v+8],[u,v+3],[u+11,v-7]],mint,3)
  }
  spot(joints[3],7,ink)
  g.beginPath()
  g.moveTo(-6,143)
  for(let i=0;i<5;i++){
    const [u,v]=tendon[i],[w,z]=tendon[i+1]
    g.quadraticCurveTo(u,v,(u+w)/2,(v+z)/2)
  }
  g.lineTo(...tendon[5])
  g.strokeStyle=coral;g.lineWidth=5;g.stroke()
  g.restore()
  for(const [j,[s,c]] of [['Skin','#dfa47f'],['Fat','#d58b40'],['Bone',ink],['Ligament',mint],['Flexor',coral]].entries()){
    spot([365,31+j*27],5,c);label(s,381,37+j*27,c)
  }
  label('Nut to pad',360,179)
  label((1000*p[k+1]).toFixed(1)+' mm',360,202,ink)
}
function armView(p){
  const {path,spot,label}=section('armStudy')
  const shoulder=[220,190], elbow=reach(shoulder,-302*.395,p[30])
  const wrist=reach(elbow,-255*.395,p[30]+p[31])
  const hand=reach(wrist,-85*.395,p[30]+p[31]+p[32])
  const [x,y]=hand
  path([shoulder,elbow,wrist,hand],'#67443b',32)
  path([shoulder,elbow,wrist,hand],ink,10)
  for(const joint of [shoulder,elbow,wrist]){
    spot(joint,12,mint);spot(joint,8,'#1b3436')
  }
  const pivot=setup.hand.posture.thumbAt,tilt=Math.sin(p[81]),tip=395*p[82]
  const at=x+395*((p[83]||p[3])-pivot),end=395*(.65-pivot)
  const seat=p[83]?y+4-395*p[80]:y+4
  path([[x-20,y-7+20*tilt],[x+end/2,y-3-end/2*tilt-.3125*tip],[x+end,y-8-end*tilt-tip]],'#cd8052',4)
  path([[x,y+4],[at,seat],[x+end,y+4-end*tilt-tip]],ink,3)
  spot(hand,11,gold)
  spot([at,seat],6,p[34]?mint:quiet)
  label('Grip',x-45,y-11,gold)
  label('Elbow',elbow[0]-67,elbow[1]-14)
  label('Shoulder',240,196)
  label('Travel',16,182)
  label(Math.round(p[3]*1000)+' mm',16,205,ink)
  // Transverse projection of the shared ribbon over the curved bridge.
  const u=365+43*p[33],v=116+5.6*(p[33]-1.5)**2
  const slope=11.2*(p[33]-1.5)/43
  const gap=Math.max(0,p[80])*3700
  path([[343,v+(343-u)*slope-8-gap],[516,v+(516-u)*slope-8-gap]],gold,4)
  for(let i=0;i<4;i++){
    const x=365+i*43,c=p[34]&(1<<i)?mint:quiet
    spot([x,116+5.6*(i-1.5)**2],8-i,c)
    label('GDAE'[i],x-5,164,c)
  }
  label('Across bridge',365,196)
}
const lanes=mask=>[...'GDAE'].filter((_,i)=>mask&(1<<i)).join(' + ')
function study(p){
  // The original packet returns to the worklet after this call.
  if(p!==seenPose)seenPose.set(p)
  const mask=p[34]
  let id=fingerNames.findIndex((_,i)=>p[36+10*i]&(1<<latest))
  if(id<0)id=fingerNames.findIndex((_,i)=>p[36+10*i])
  if(id>=0)followed=id
  id=watching>=0?watching:followed
  for(let i=0;i<4;i++)selectors[i+1].classList.toggle('contact',p[42+10*i]>.001)
  const k=36+10*id
  // During substitution two pads can touch, but only one sets the stop.
  const state=p[k+6]>0?(p[k]?lanes(p[k]):'in contact'):(p[k]?'approaching '+lanes(p[k]):'lifted')
  $('digits').textContent=fingerNames[id]+' · '+state
  $('onHair').textContent=mask?lanes(mask):p[80]>0?(1000*p[80]).toFixed(1)+' mm above':!p[35]?'At rest':Math.abs(p[28]-p[29])>.0005?'Shifting':'Approach'
  $('nearHair').textContent=p[76].toFixed(2)+' N'
  $('farHair').textContent=p[77].toFixed(2)+' N'
  $('bowIndex').textContent=p[105].toFixed(2)+' N'
  $('bowThumb').textContent=p[141].toFixed(2)+' N'
  $('neckThumb').textContent=p[96].toFixed(2)+' N'
  $('pad').textContent=p[k+6].toFixed(2)+' N'
  $('tension').textContent=p[k+7].toFixed(2)+' N'
  $('indent').textContent=((p[k+8]+p[k+9])*1000).toFixed(2)+' mm'
  $('layers').textContent='Skin '+(1000*p[k+8]).toFixed(2)+' mm · Fat '+(1000*p[k+9]).toFixed(2)+' mm'
  for(const [j,id] of ['shoulder','elbow','wrist'].entries())$(id).textContent=Math.round(p[30+j]*180/Math.PI)+'°'
  fingerView(p,id,k)
  pullHistory(id)
  armView(p)
}
function playerOptions(){
  $('firmValue').textContent=$('firm').value+'%'
  if(ready)post({type:'player',firmness:physical?Number($('firm').value)/100:0})
}
$('physical').onclick=()=>{
  stop()
  physical=!physical
  $('bowTrail').hidden=!physical
  if(!physical&&view>=7)view=0
  showStage()
  $('physical').textContent=physical?'One bow':'Independent'
  $('physical').setAttribute('aria-pressed',String(physical))
  $('anatomy').hidden=!physical
  instructions()
  playerOptions()
  options()
  resetMeters()
}
$('firm').oninput=playerOptions
toggle(location.hash==='#strings'?'board':location.hash==='#piano'?'keys':'melody')
playerOptions()
chooseStation(true)
study(rest)
// Match the diagrams to the actual display. Shrinking the desktop buffer
// threefold on a phone drops thin details on the ligaments and lettering.
if(typeof ResizeObserver==='function'){
  const diagrams=new ResizeObserver(entries=>{
    for(const {target,contentRect} of entries){
      if(!contentRect.width)continue
      const scale=Math.min(2*devicePixelRatio,3)
      target.width=Math.round(contentRect.width*scale)
      target.height=Math.round(contentRect.height*scale)
    }
    if(physical)study(seenPose)
  })
  diagrams.observe($('fingerStudy'))
  diagrams.observe($('pullHistory'))
  diagrams.observe($('armStudy'))
}
placeBow(rest,0)
options()
trace()
scopeObserver?.observe(scope)
// Show the playing posture even before the first gesture. The flat
// controls stay usable during GPU startup and on unsupported devices.
chooseStage(({'#2d':-1,'#grip':8,'#left-hand':9})[location.hash]??7)
