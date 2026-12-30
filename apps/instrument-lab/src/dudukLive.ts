import {el,get,label,rate,jointsWidth,type Take} from './dudukProbes'
import type {Probe} from './dudukStage'
import type {Gesture} from './dudukArticulation'
import {Spectrum,windowSize} from './dudukSpectrum'
import {shortcuts as keys,windGesture} from './dudukMidi'
import {midiPermission} from './live/midiInput'
import {listenToMidi} from './live/midiPorts'
import {monophonicMidi,type Held} from './live/monophonicMidi'
import {playAsMusic} from './live/liveAudio'
import outputURL from './dudukAudio.worklet.js?worker&url'

export type Instant={probe:Probe,inlet:Float32Array,gaps:Float32Array,spectrum:Spectrum}
/** The audio clock. Phones start it only inside the tap that asks for it, and
 * the instrument may still have to arrive after that. */
export function listening(){
  playAsMusic()
  const context=new AudioContext({latencyHint:'interactive',sampleRate:rate})
  void context.resume().catch(()=>{/* performer() asks again */})
  return context
}
export function performer(take:Take,report:(message:string)=>void,context=listening()){
  const worker=new Worker(new URL('./dudukWind.ts',import.meta.url),{type:'module'})
  const notes=Object.keys(take.chart).map(Number)
  const list=el('keys')
  const held=new Map<string,Held>()
  let breathStrip:number|undefined
  let pending:{id:string,key:Held,until:number,release?:number}|undefined
  const idle:Gesture={key:-1,mask:0,pressure:0,push:0,lip:0,gap:300,shade:1,bridle:300,
    firstGap:300,firstLip:0,brace:0,tongue:0,modulation:0,repeat:false,releaseFrames:4096,slur:true,refill:false}
  let shape={...idle},owner='',stopping=false
  const midi=el<HTMLButtonElement>('midi'),status=el('midiStatus'),playing=el('midiNote')
  let ports:ReturnType<typeof listenToMidi>|undefined
  const frames=768
  let output:AudioWorkletNode|undefined
  let current:Instant|undefined,ready=false,resetting=false,done=false,failed=false
  let average=0,lastDisplay=0
  const speed=el('speed')
  const air=el<HTMLInputElement>('air'),lip=el<HTMLInputElement>('lip')
  const bridle=el<HTMLInputElement>('bridle')
  const vibrato=el<HTMLInputElement>('vibrato'),stroke=el<HTMLSelectElement>('stroke')
  const tongue=el<HTMLButtonElement>('tongue'),inhale=el<HTMLButtonElement>('breathe')
  function disconnect(){
    ports?.dispose();ports=undefined;midi.onclick=null;midi.disabled=true
    playing.textContent='';status.textContent=''
    output?.disconnect();output?.port.close()
    worker.terminate();context.onstatechange=null
    if(context.state!=='closed')void context.close()
  }
  let highlighted=-1
  function highlight(note:number){
    if(note===highlighted)return
    highlighted=note
    tongue.disabled=inhale.disabled=note<0
    Array.from(list.children).forEach((b,i)=>b.setAttribute('aria-pressed',String(notes[i]===note)))
  }
  function fail(error:unknown){
    if(done||failed)return
    failed=true;current=undefined;disconnect();highlight(-1)
    for(const b of list.querySelectorAll('button'))b.disabled=true
    speed.textContent='Sound unavailable'
    report(String(error)+' · Select Play it to retry')
  }
  function send(key?:Held,repeat=false,release=.5,time=performance.now(),refill=false){
    const expression=key?.read?.()??(breathStrip===undefined?undefined:{
      velocity:.5,breath:breathStrip,expression:1,bend:0,pressure:0,timbre:0,modulation:0,soft:0
    })
    const controls=key?windGesture(take.chart[key.note]!,air.valueAsNumber,lip.valueAsNumber,expression):
      {...shape,pressure:0,modulation:0}
    const next:Gesture={...controls,key:key?.note??-1,bridle:bridle.valueAsNumber,
      modulation:key?Math.max(controls.modulation,vibrato.valueAsNumber):0,
      tremolo:key&&stroke.value==='repeat'?1:key?controls.tremolo:0,
      slur:stroke.value==='slur'||!!expression?.legato,
      repeat,refill,releaseFrames:Math.round((44-24*release)*128)}
    if(!repeat&&!refill&&(Object.keys(next) as (keyof Gesture)[]).every(k=>next[k]===shape[k]))return
    shape=next
    worker.postMessage({shape,time})
    shape.repeat=shape.refill=false
  }
  function gesture(repeat=false,release?:number,cancel?:string,time?:number,pressed=false){
    if(done||failed||stopping)return
    const id=Array.from(held.keys()).at(-1)
    const key=id?held.get(id):undefined
    // A manager panic also removes member keys. Their ids do not
    // share the manager's channel prefix, even on the same port.
    if(cancel&&pending&&(pending.id.startsWith(cancel)||pending.release===undefined&&!held.has(pending.id)))pending=undefined
    if(cancel&&(owner.startsWith(cancel)||shape.key>=0&&!held.has(owner)))silence()
    highlight(key?.note??-1)
    const line=key?.device?label(key.note)+' · '+key.device:''
    if(playing.textContent!==line)playing.textContent=line
    if(!ready||resetting||context.state!=='running'){
      // A tap can end while the module loads or Web Audio resumes.
      // Keep just the last attack. Never play a stale sequence on load.
      if(key&&id)pending={id,key,until:performance.now()+500}
      else if(pending&&release!==undefined)pending.release=release
      return
    }
    if(!key&&pending&&performance.now()<pending.until){
      owner=pending.id
      send(pending.key)
      release??=pending.release
    }
    pending=undefined
    if(id)owner=id
    send(key,repeat||pressed&&key?.note===shape.key,release,time)
  }
  function wake(){
    if(context.state!=='running')void context.resume().then(()=>gesture()).catch(fail)
  }
  function press(id:string,key:number,time?:number){
    if(key<0||key>=notes.length||done||failed||held.get(id)?.note===notes[key])return
    held.delete(id);held.set(id,{note:notes[key]!})
    wake()
    gesture(false,undefined,undefined,time,true)
  }
  function release(id:string,time?:number){
    if(held.delete(id))gesture(false,undefined,undefined,time)
  }
  function silence(){
    owner=''
    if(done||failed||resetting||!ready)return
    current=undefined;resetting=true
    shape={...idle}
    worker.postMessage({reset:true,bridle:bridle.valueAsNumber})
  }
  function stop(){
    stopping=true
    pending=undefined;held.clear();highlight(-1);playing.textContent=''
    ports?.reset()
    stopping=false
    silence()
  }
  const attach=monophonicMidi(held,{
    // A separate breath box or pedalboard need not transmit on the
    // keyboard's channel. Keep bend and pressure local to each player.
    omniAccessories:true,cancelZone:true,
    lastBreath(value){
      breathStrip=value
      // A breath strip also works with typing and touch. For MIDI
      // keys let the shared controller layer resolve the channel.
      const playing=Array.from(held.values()).at(-1)
      if(playing&&!playing.read)gesture()
    },
    available(){
      if(done||failed||document.hidden||el<HTMLDialogElement>('method').open)return false
      if(context.state!=='running'){
        playing.textContent='Tap a key here to start sound.'
        return false
      }
      // Follow the same bounded pending-attack path as touch during
      // module loading and while a previous note is being flushed.
      return true
    },
    supports:note=>notes.includes(note),
    outside(name,note){playing.textContent=label(note)+' outside E3–A4 · '+name},
    changed:gesture
  })
  function enableMidi(){
    if(done||failed||ports)return
    midi.textContent='Disconnect MIDI'
    ports=listenToMidi(attach,(message,denied)=>{
      if(done||failed)return
      status.textContent=message
      if(denied){ports?.dispose();ports=undefined;midi.textContent='Retry MIDI'}
    })
  }
  const supported=typeof navigator.requestMIDIAccess==='function'
  midi.hidden=!supported;midi.disabled=false;midi.textContent='Connect MIDI'
  status.textContent=supported?'All channels · E3–A4':'Web MIDI unavailable here. Play with keys or touch.'
  let manual=false
  midi.onclick=()=>{
    manual=true
    if(!ports){enableMidi();return}
    ports.dispose();ports=undefined
    status.textContent='MIDI disconnected';playing.textContent=''
    midi.textContent='Connect MIDI'
  }
  if(supported)void midiPermission().then(permission=>{
    if(!manual&&permission==='granted')enableMidi()
  })
  function heard(e:MessageEvent){
    if(done||failed)return
    if(e.data.ready){
      const pose:Float32Array=e.data.pose
      shape.bridle=e.data.bridle
      current={spectrum:new Spectrum(),inlet:new Float32Array(windowSize),gaps:new Float32Array(frames).fill(pose[0]!),
        probe:{tip:pose.subarray(0,6),row:pose.subarray(6,102),player:pose.subarray(102,102+jointsWidth),oral:pose.subarray(102+jointsWidth)}}
      ready=true;resetting=false
      speed.textContent='Ready · direct mic'
      gesture();return
    }
    if(resetting)return
    try{
      const out:Float32Array=e.data.out
      const n=(out.length-102-jointsWidth-41)/3
      if(n!==frames)throw Error('Incompatible wind packet')
      const {inlet,spectrum}=current!
      inlet.copyWithin(0,n)
      inlet.set(out.subarray(n,2*n),inlet.length-n)
      spectrum.heard(inlet)
      const player=3*n+102
      current={inlet,spectrum,gaps:out.subarray(2*n,3*n),
        probe:{tip:out.subarray(3*n,3*n+6),row:out.subarray(3*n+6,player),
          player:out.subarray(player,player+jointsWidth),oral:out.subarray(player+jointsWidth)}}
      const now=context.currentTime
      average=average?.94*average+.06*e.data.elapsed:e.data.elapsed
      if(now-lastDisplay>.145||e.data.tail){
        lastDisplay=now
        const gaps=e.data.gaps
        speed.textContent=(1000*n/rate/average).toFixed(2)+'×'+(gaps?' · '+gaps+(gaps===1?' gap':' gaps'):' · direct mic')
      }
    }catch(err){fail(err)}
  }
  worker.onmessage=e=>fail(e.data.error)
  worker.onerror=e=>fail(e.message)
  context.onstatechange=()=>{
    if(context.state==='running')gesture()
    else stop()
  }
  speed.textContent='Opening wind solver…'
  void context.resume().catch(fail)
  async function connect(){
    if(!context.audioWorklet||context.sampleRate!==rate)throw Error('Live playing needs 48 kHz Web Audio on HTTPS or localhost')
    const [module]=await Promise.all([get('./wind.wasm',import.meta.env.DUDUK_WASM),context.audioWorklet.addModule(outputURL)])
    if(done||failed)return
    // Shared transport keeps three packets behind the four at the
    // speaker. It stays independent of page and graphics work.
    const stride=3+3*frames+102+jointsWidth+41
    const ring=window.crossOriginIsolated&&typeof SharedArrayBuffer==='function'
      ?new SharedArrayBuffer(4*(1+3*stride)):undefined
    speed.title='Solver speed relative to playback. '+(ring?'Shared audio queue.':'Using message ports while shared memory is unavailable.')
    output=new AudioWorkletNode(context,'duduk-output',{numberOfInputs:0,numberOfOutputs:1,outputChannelCount:[1],processorOptions:{frames,ring,stride}})
    const {port1,port2}=new MessageChannel()
    output.port.onmessage=heard
    output.onprocessorerror=()=>fail('Audio output stopped')
    output.port.postMessage(port1,[port1])
    output.connect(context.destination)
    worker.postMessage({module,speaker:port2,ring,stride,bridle:bridle.valueAsNumber},[module,port2])
  }
  void connect().catch(fail)
  list.replaceChildren()
  notes.forEach((note,i)=>{
    const button=document.createElement('button'),shortcut=document.createElement('small')
    button.textContent=label(note);shortcut.textContent=keys[i]!.toUpperCase()
    button.append(shortcut);list.append(button)
    button.setAttribute('aria-pressed','false')
    button.setAttribute('aria-keyshortcuts',keys[i]!)
    button.onpointerdown=e=>{
      if(e.button!==0)return
      e.preventDefault();button.setPointerCapture(e.pointerId);press('p'+e.pointerId,i,e.timeStamp)
    }
    button.onpointermove=e=>{
      const id='p'+e.pointerId
      if(!held.has(id)||!button.hasPointerCapture(e.pointerId))return
      const target=document.elementFromPoint(e.clientX,e.clientY)?.closest('button')
      if(target?.parentElement===list)press(id,Array.from(list.children).indexOf(target),e.timeStamp)
    }
    button.onpointerup=e=>{
      release('p'+e.pointerId,e.timeStamp)
      // A finger's touch counts as a tap only once it lifts.
      if(!done&&!failed)wake()
    }
    button.onpointercancel=button.onlostpointercapture=e=>{
      const id='p'+e.pointerId
      if(held.has(id)){pending=undefined;release(id)}
    }
    button.onclick=e=>{
      if(e.detail===0){press('access',i);release('access')}
    }
  })
  highlight(-1)
  function articulate(refill:boolean,time:number){
    const key=Array.from(held.values()).at(-1)
    if(key&&ready&&!resetting&&!done&&!failed&&context.state==='running')
      send(key,!refill,.5,time,refill)
  }
  for(const button of [tongue,inhale]){
    button.onpointerdown=e=>{
      if(e.button!==0)return
      e.preventDefault()
      articulate(button===inhale,e.timeStamp)
    }
    button.onclick=e=>{if(e.detail===0)articulate(button===inhale,e.timeStamp)}
  }
  const onKey=(ev:KeyboardEvent)=>{
    const id='k'+(ev.code||ev.key.toLowerCase())
    if(ev.type==='keyup'){release(id,ev.timeStamp);return}
    if(ev.ctrlKey||ev.altKey||ev.metaKey||el<HTMLDialogElement>('method').open)return
    if(ev.key==='Escape'){stop();return}
    const target=ev.target
    if(target instanceof HTMLSelectElement&&target!==stroke)return
    const letter=ev.key.toLowerCase()
    if(letter==='t'||letter==='b'){
      if(held.size){
        ev.preventDefault()
        if(!ev.repeat)articulate(letter==='b',ev.timeStamp)
      }
      return
    }
    const i=target instanceof HTMLButtonElement&&target.parentElement===list&&['Enter',' '].includes(ev.key)?
      Array.from(list.children).indexOf(target):ev.key.length===1?keys.indexOf(ev.key.toLowerCase()):-1
    if(i<0)return
    ev.preventDefault()
    if(!ev.repeat)press(id,i,ev.timeStamp)
  }
  const visible=()=>{if(document.hidden)stop()}
  window.addEventListener('keydown',onKey)
  window.addEventListener('keyup',onKey)
  window.addEventListener('blur',stop)
  document.addEventListener('visibilitychange',visible)
  air.oninput=lip.oninput=vibrato.oninput=()=>{if(held.size)gesture()}
  stroke.onchange=()=>{if(held.size)gesture()}
  function adjust(){
    const value=bridle.value+' µm'
    el('freeGap').textContent=value
    bridle.setAttribute('aria-valuetext',value+' unloaded opening')
    gesture()
  }
  bridle.oninput=adjust
  el('neutral').onclick=()=>{bridle.value='300';adjust()}
  adjust()
  return {
    stop,
    get failed(){return failed},
    read:()=>current,
    close(){
      done=true;disconnect()
      window.removeEventListener('keydown',onKey)
      window.removeEventListener('keyup',onKey)
      window.removeEventListener('blur',stop)
      document.removeEventListener('visibilitychange',visible)
      air.oninput=lip.oninput=bridle.oninput=vibrato.oninput=null
      stroke.onchange=null
      for(const b of [tongue,inhale]){
        b.disabled=true;b.onpointerdown=b.onclick=null
      }
      el('neutral').onclick=null
      list.replaceChildren()
    }
  }
}
