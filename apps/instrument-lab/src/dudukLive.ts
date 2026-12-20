import {el,get,label,rate,type Take} from './dudukProbes'
import type {Probe} from './dudukStage'

export type Instant={probe:Probe,inlet:Float32Array,gaps:Float32Array}
export function performer(take:Take,report:(message:string)=>void){
  const worker=new Worker(new URL('./dudukWind.ts',import.meta.url),{type:'module'})
  const context=new AudioContext({sampleRate:rate,latencyHint:'interactive'})
  const keys='asdfghjklzxcv'
  const notes=Object.keys(take.chart).map(Number)
  const list=el('keys')
  const shape={mask:0,pressure:0,lip:0,gap:230,shade:1}
  const queue:{at:number,out:Float32Array}[]=[]
  let current:Instant|undefined,ready=false,key=-1,done=false,running=false
  let release=0,queued=0,average=0,late=0
  const speed=el('speed')
  const air=el<HTMLInputElement>('air'),lip=el<HTMLInputElement>('lip')
  function request(){
    if(done||!ready||running)return
    if(key<0&&release<=0){queued=0;return}
    running=true
    if(key<0)release--
    worker.postMessage(shape)
  }
  function gesture(index:number){
    if(done)return
    if(index>=0)void context.resume().catch(e=>report(String(e)))
    if(key>=0&&index<0)release=21
    key=index
    Array.from(list.children).forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)))
    if(index<0){shape.pressure=0}
    else{
      const [mask,load,gap]=take.chart[notes[index]!]!
      shape.mask=mask
      shape.shade=notes[index]===58?.26:1
      shape.gap=gap
      shape.lip=Math.max(0,load+lip.valueAsNumber)
      shape.pressure=gap*15*(1+1.915*shape.lip)/(1-.3*shape.lip)*air.valueAsNumber
    }
    request()
  }
  worker.onmessage=e=>{
    if(done)return
    if(e.data.error){report(e.data.error);return}
    if(e.data.ready){ready=true;speed.textContent='Ready · direct microphone';request();return}
    const data:Float32Array=e.data.out
    const n=(data.length-102)/3
    const buf=context.createBuffer(1,n,rate)
    buf.getChannelData(0).set(data.subarray(0,n))
    const source=context.createBufferSource()
    source.buffer=buf;source.connect(context.destination)
    const now=context.currentTime
    if(queued&&queued<now)late++
    queued=Math.max(queued,now+(queued?0:.085))
    source.start(queued)
    queued+=buf.duration
    queue.push({at:queued,out:data})
    average=average?.94*average+.06*e.data.elapsed:e.data.elapsed
    speed.textContent=(1000*buf.duration/average).toFixed(2)+'× real time'+(late?' · '+late+' gaps':' · direct mic')
    // Bound input latency even if this computer solves faster than real time.
    const next=Math.max(0,(queued-now-.093)*1000)
    if(next>2)window.setTimeout(()=>{running=false;request()},next)
    else{running=false;request()}
  }
  worker.onerror=e=>report(e.message)
  speed.textContent='Opening wind solver…'
  void get('./wind.wasm',import.meta.env.DUDUK_WASM).then(module=>{
    if(!done)worker.postMessage({module},[module])
  }).catch(e=>report(String(e)))
  list.replaceChildren()
  notes.forEach((note,i)=>{
    const button=document.createElement('button'),shortcut=document.createElement('small')
    button.textContent=label(note);shortcut.textContent=keys[i]!.toUpperCase()
    button.append(shortcut);list.append(button)
    button.onpointerdown=e=>{e.preventDefault();button.setPointerCapture(e.pointerId);gesture(i)}
    button.onlostpointercapture=()=>{if(key===i)gesture(-1)}
    button.onkeydown=e=>{if(['Enter',' '].includes(e.key)&&!e.repeat)gesture(i)}
    button.onkeyup=e=>{if(['Enter',' '].includes(e.key))gesture(-1)}
  })
  const onKey=(ev:KeyboardEvent)=>{
    if(ev.ctrlKey||ev.altKey||ev.metaKey||ev.repeat||ev.key.length!==1||el<HTMLDialogElement>('method').open)return
    const i=keys.indexOf(ev.key.toLowerCase())
    if(i<0)return
    ev.preventDefault()
    if(ev.type==='keydown')gesture(i)
    else if(i===key)gesture(-1)
  }
  const stop=()=>gesture(-1)
  window.addEventListener('keydown',onKey)
  window.addEventListener('keyup',onKey)
  window.addEventListener('blur',stop)
  air.oninput=lip.oninput=()=>gesture(key)
  return {
    read(){
      while(queue.length&&queue[0]!.at<=context.currentTime){
        const {out}=queue.shift()!,n=(out.length-102)/3
        const inlet=new Float32Array(2048)
        if(current)inlet.set(current.inlet.subarray(n))
        inlet.set(out.subarray(n,2*n),2048-n)
        current={inlet,gaps:out.subarray(3*n-768,3*n),
          probe:{tip:out.subarray(3*n,3*n+6),row:out.subarray(3*n+6)}}
      }
      return current
    },
    close(){
      done=true;worker.terminate();void context.close()
      window.removeEventListener('keydown',onKey)
      window.removeEventListener('keyup',onKey)
      window.removeEventListener('blur',stop)
    }
  }
}
