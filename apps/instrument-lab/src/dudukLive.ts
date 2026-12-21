import {el,get,label,rate,jointsWidth,type Take} from './dudukProbes'
import type {Probe} from './dudukStage'
import type {Gesture} from './dudukWind'
import {Spectrum,windowSize} from './dudukSpectrum'
import {shortcuts as keys,windGesture} from './dudukMidi'
import {midiPermission} from './live/midiInput'
import {listenToMidi} from './live/midiPorts'
import {monophonicMidi,type Held} from './live/monophonicMidi'
import outputURL from './dudukAudio.worklet.js?worker&url'

export type Instant={probe:Probe,inlet:Float32Array,gaps:Float32Array,spectrum:Spectrum}
export function performer(take:Take,report:(message:string)=>void){
  const context=new AudioContext({latencyHint:'interactive',sampleRate:rate})
  const worker=new Worker(new URL('./dudukWind.ts',import.meta.url),{type:'module'})
  const notes=Object.keys(take.chart).map(Number)
  const list=el('keys')
  const held=new Map<string,Held>()
  let pending:{id:string,key:Held,until:number,release?:number}|undefined
  const idle:Gesture={key:-1,mask:0,pressure:0,push:0,lip:0,gap:300,shade:1,bridle:300,
    tongue:0,modulation:0,repeat:false,releaseBlocks:32}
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
    Array.from(list.children).forEach((b,i)=>b.setAttribute('aria-pressed',String(notes[i]===note)))
  }
  function fail(error:unknown){
    if(done||failed)return
    failed=true;current=undefined;disconnect();highlight(-1)
    for(const b of list.querySelectorAll('button'))b.disabled=true
    speed.textContent='Sound unavailable'
    report(String(error)+' · Select Play it to retry')
  }
  function send(key?:Held,repeat=false,release=.5){
    const controls=key?windGesture(take.chart[key.note]!,air.valueAsNumber,lip.valueAsNumber,key.read?.()):
      {...shape,pressure:0,modulation:0}
    const next:Gesture={...controls,key:key?.note??-1,bridle:bridle.valueAsNumber,
      repeat,releaseBlocks:Math.round(44-24*release)}
    if(!repeat&&(Object.keys(next) as (keyof Gesture)[]).every(k=>next[k]===shape[k]))return
    shape=next
    worker.postMessage({shape})
    shape.repeat=false
  }
  function gesture(repeat=false,release?:number,cancel?:string){
    if(done||failed||stopping)return
    const id=Array.from(held.keys()).at(-1)
    const key=id?held.get(id):undefined
    if(cancel&&pending?.id.startsWith(cancel))pending=undefined
    if(cancel&&owner.startsWith(cancel))silence()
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
    send(key,repeat,release)
  }
  function press(id:string,key:number){
    if(key<0||key>=notes.length||done||failed||held.get(id)?.note===notes[key])return
    held.delete(id);held.set(id,{note:notes[key]!})
    if(context.state!=='running')void context.resume().then(()=>gesture()).catch(fail)
    gesture()
  }
  function release(id:string){
    if(held.delete(id))gesture()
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
    available(){
      if(done||failed||document.hidden||el<HTMLDialogElement>('method').open)return false
      if(context.state!=='running'){
        playing.textContent='Tap a key here to start sound.'
        return false
      }
      return ready&&!resetting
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
      speed.textContent='Ready · direct microphone'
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
        speed.textContent=(1000*n/rate/average).toFixed(2)+'× real time'+(gaps?' · '+gaps+(gaps===1?' gap':' gaps'):' · direct mic')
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
    // Some browsers deliver even worker-to-worklet port messages via
    // the page event loop. Keep three more blocks behind the four
    // at the speaker, with the same total latency on either transport.
    const stride=3+3*frames+102+jointsWidth+41
    const ring=window.crossOriginIsolated&&typeof SharedArrayBuffer==='function'
      ?new SharedArrayBuffer(4*(1+3*stride)):undefined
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
      e.preventDefault();button.setPointerCapture(e.pointerId);press('p'+e.pointerId,i)
    }
    button.onpointermove=e=>{
      const id='p'+e.pointerId
      if(!held.has(id)||!button.hasPointerCapture(e.pointerId))return
      const target=document.elementFromPoint(e.clientX,e.clientY)?.closest('button')
      if(target?.parentElement===list)press(id,Array.from(list.children).indexOf(target))
    }
    button.onpointerup=e=>release('p'+e.pointerId)
    button.onpointercancel=button.onlostpointercapture=e=>{
      const id='p'+e.pointerId
      if(held.has(id)){pending=undefined;release(id)}
    }
    button.onclick=e=>{
      if(e.detail===0){press('access',i);release('access')}
    }
  })
  highlight(-1)
  const onKey=(ev:KeyboardEvent)=>{
    const id='k'+(ev.code||ev.key.toLowerCase())
    if(ev.type==='keyup'){release(id);return}
    if(ev.ctrlKey||ev.altKey||ev.metaKey||el<HTMLDialogElement>('method').open)return
    if(ev.key==='Escape'){stop();return}
    const target=ev.target
    const i=target instanceof HTMLButtonElement&&target.parentElement===list&&['Enter',' '].includes(ev.key)?
      Array.from(list.children).indexOf(target):ev.key.length===1?keys.indexOf(ev.key.toLowerCase()):-1
    if(i<0)return
    ev.preventDefault()
    if(!ev.repeat)press(id,i)
  }
  const visible=()=>{if(document.hidden)stop()}
  window.addEventListener('keydown',onKey)
  window.addEventListener('keyup',onKey)
  window.addEventListener('blur',stop)
  document.addEventListener('visibilitychange',visible)
  air.oninput=lip.oninput=()=>{if(held.size)gesture()}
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
      air.oninput=lip.oninput=bridle.oninput=null
      el('neutral').onclick=null
      list.replaceChildren()
    }
  }
}
