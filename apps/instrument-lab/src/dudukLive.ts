import {el,get,label,rate,jointsWidth,type Take} from './dudukProbes'
import type {Probe} from './dudukStage'
import type {Gesture} from './dudukWind'
import {Spectrum,windowSize} from './dudukSpectrum'
import outputURL from './dudukAudio.worklet.js?worker&url'

export type Instant={probe:Probe,inlet:Float32Array,gaps:Float32Array,spectrum:Spectrum}
export function performer(take:Take,report:(message:string)=>void){
  const context=new AudioContext({latencyHint:'interactive',sampleRate:rate})
  const worker=new Worker(new URL('./dudukWind.ts',import.meta.url),{type:'module'})
  const keys='asdfghjklzxcv'
  const notes=Object.keys(take.chart).map(Number)
  const list=el('keys')
  const held=new Map<string,number>()
  let pending:{key:number,until:number}|undefined
  const shape:Gesture={key:-1,mask:0,pressure:0,push:0,lip:0,gap:300,shade:1,bridle:300}
  const frames=768
  let output:AudioWorkletNode|undefined
  let current:Instant|undefined,ready=false,resetting=false,done=false,failed=false
  let average=0,lastDisplay=0
  const speed=el('speed')
  const air=el<HTMLInputElement>('air'),lip=el<HTMLInputElement>('lip')
  const bridle=el<HTMLInputElement>('bridle')
  function disconnect(){
    output?.disconnect();output?.port.close()
    worker.terminate();context.onstatechange=null
    if(context.state!=='closed')void context.close()
  }
  function highlight(key:number){
    Array.from(list.children).forEach((b,i)=>b.setAttribute('aria-pressed',String(i===key)))
  }
  function fail(error:unknown){
    if(done||failed)return
    failed=true;current=undefined;disconnect();highlight(-1)
    for(const b of list.querySelectorAll('button'))b.disabled=true
    speed.textContent='Sound unavailable'
    report(String(error)+' · Select Play it to retry')
  }
  function send(key:number,force=false){
    if(key===shape.key&&!force&&shape.bridle===bridle.valueAsNumber)return
    shape.bridle=bridle.valueAsNumber
    shape.key=key
    if(key<0)shape.pressure=0
    else{
      const note=notes[key]!
      const [mask,load,gap]=take.chart[note]!
      shape.mask=mask
      shape.shade=note===60?take.shadeC:note===58?take.shade:1
      shape.gap=gap
      shape.lip=Math.max(0,load+lip.valueAsNumber)
      shape.pressure=gap*15*(1+1.915*shape.lip)/(1-.3*shape.lip)*air.valueAsNumber
      // Leave the player's strongest breath at the end of the slider.
      // An extra push there keeps the blades shut after the tongue lifts.
      shape.push=Math.min(.24,Number(air.max)/air.valueAsNumber-1)
    }
    worker.postMessage({shape})
  }
  function gesture(force=false){
    if(done||failed)return
    const key=Array.from(held.values()).at(-1)??-1
    highlight(key)
    if(!ready||resetting||context.state!=='running'){
      // A tap can end while the module loads or Web Audio resumes.
      // Keep just the last attack. Never play a stale sequence on load.
      if(key>=0)pending={key,until:performance.now()+500}
      return
    }
    if(key<0&&pending&&performance.now()<pending.until)send(pending.key)
    pending=undefined
    send(key,force)
  }
  function press(id:string,key:number){
    if(key<0||key>=notes.length||done||failed||held.get(id)===key)return
    held.delete(id);held.set(id,key)
    if(context.state!=='running')void context.resume().then(()=>gesture()).catch(fail)
    gesture()
  }
  function release(id:string){
    if(held.delete(id))gesture()
  }
  function stop(){
    pending=undefined;held.clear();highlight(-1)
    if(done||failed||resetting||!ready)return
    current=undefined;resetting=true
    Object.assign(shape,{key:-1,mask:0,pressure:0,push:0,lip:0,gap:300,shade:1})
    worker.postMessage({reset:true,bridle:bridle.valueAsNumber})
  }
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
  air.oninput=lip.oninput=()=>{if(held.size)gesture(true)}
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
