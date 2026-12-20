import {el,get,label,rate,jointsWidth,type Take} from './dudukProbes'
import type {Probe} from './dudukStage'
import type {Gesture} from './dudukWind'

export type Instant={probe:Probe,inlet:Float32Array,gaps:Float32Array}
export function performer(take:Take,report:(message:string)=>void){
  const context=new AudioContext({latencyHint:'interactive'})
  const worker=new Worker(new URL('./dudukWind.ts',import.meta.url),{type:'module'})
  const keys='asdfghjklzxcv'
  const notes=Object.keys(take.chart).map(Number)
  const list=el('keys')
  const held=new Map<string,number>()
  const shape:Gesture={key:-1,mask:0,pressure:0,lip:0,gap:230,shade:1}
  const queue:{at:number,out:Float32Array,n:number}[]=[]
  const playing=new Set<AudioBufferSourceNode>()
  let current:Instant|undefined,ready=false,resetting=false,done=false,failed=false
  let queued=0,average=0,late=0,lastDisplay=0
  let tail=true
  const speed=el('speed')
  const air=el<HTMLInputElement>('air'),lip=el<HTMLInputElement>('lip')
  function clear(){
    for(const source of playing){source.onended=null;source.stop();source.disconnect()}
    playing.clear();queue.length=0;queued=0;tail=true;current=undefined
  }
  function highlight(key:number){
    Array.from(list.children).forEach((b,i)=>b.setAttribute('aria-pressed',String(i===key)))
  }
  function fail(error:unknown){
    if(done||failed)return
    failed=true;clear();highlight(-1);worker.terminate()
    for(const b of list.querySelectorAll('button'))b.disabled=true
    speed.textContent='Sound unavailable'
    report(String(error)+' · Select Play it to retry')
  }
  function gesture(force=false){
    if(done||failed)return
    const key=Array.from(held.values()).at(-1)??-1
    highlight(key)
    if(!ready||resetting||context.state!=='running'||key===shape.key&&!force)return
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
    }
    worker.postMessage({shape})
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
    held.clear();highlight(-1)
    if(done||failed||resetting||!ready)return
    clear();shape.key=-1;resetting=true
    worker.postMessage({reset:true})
  }
  worker.onmessage=e=>{
    if(done||failed)return
    if(e.data.error){fail(e.data.error);return}
    if(e.data.ready){
      const pose:Float32Array=e.data.pose
      current={inlet:new Float32Array(2048),gaps:new Float32Array(768).fill(pose[0]!),
        probe:{tip:pose.subarray(0,6),row:pose.subarray(6,102),player:pose.subarray(102,102+jointsWidth),oral:pose.subarray(102+jointsWidth)}}
      ready=true;resetting=false
      speed.textContent='Ready · direct microphone'
      gesture();return
    }
    if(resetting)return
    try{
      const data:Float32Array=e.data.out
      const n=(data.length-102-jointsWidth-41)/3
      if(n!==768)throw Error('Incompatible wind packet')
      const buf=context.createBuffer(1,n,rate)
      buf.getChannelData(0).set(data.subarray(0,n))
      const source=context.createBufferSource()
      source.buffer=buf;source.connect(context.destination)
      const now=context.currentTime
      if(queued<now+.001){
        if(!tail)late++
        queued=now+(late?.086:.052)
      }
      tail=e.data.tail
      playing.add(source)
      source.onended=()=>{
        if(!playing.delete(source))return
        source.disconnect()
        if(!done&&!failed&&!resetting)worker.postMessage({credit:1})
      }
      source.start(queued)
      queued+=buf.duration
      queue.push({at:queued,out:data,n})
      average=average?.94*average+.06*e.data.elapsed:e.data.elapsed
      if(now-lastDisplay>.145){
        lastDisplay=now
        speed.textContent=(1000*buf.duration/average).toFixed(2)+'× real time'+(late?' · '+late+' gaps':' · direct mic')
      }
    }catch(err){fail(err)}
  }
  worker.onerror=e=>fail(e.message)
  context.onstatechange=()=>{
    if(context.state==='running')gesture()
    else if(playing.size||shape.key>=0)stop()
  }
  speed.textContent='Opening wind solver…'
  void context.resume().catch(fail)
  void get('./wind.wasm',import.meta.env.DUDUK_WASM).then(module=>{
    if(!done&&!failed)worker.postMessage({module},[module])
  }).catch(fail)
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
    button.onpointerup=button.onpointercancel=button.onlostpointercapture=e=>release('p'+e.pointerId)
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
  return {
    stop,
    get failed(){return failed},
    read(){
      while(queue.length&&queue[0]!.at<=context.currentTime){
        const {out,n}=queue.shift()!
        const inlet=new Float32Array(2048)
        if(current)inlet.set(current.inlet.subarray(n))
        inlet.set(out.subarray(n,2*n),2048-n)
        const player=3*n+102
        current={inlet,gaps:out.subarray(2*n,3*n),
          probe:{tip:out.subarray(3*n,3*n+6),row:out.subarray(3*n+6,player),
            player:out.subarray(player,player+jointsWidth),oral:out.subarray(player+jointsWidth)}}
      }
      return current
    },
    close(){
      done=true;clear();worker.terminate();context.onstatechange=null;void context.close()
      window.removeEventListener('keydown',onKey)
      window.removeEventListener('keyup',onKey)
      window.removeEventListener('blur',stop)
      document.removeEventListener('visibilitychange',visible)
      air.oninput=lip.oninput=null
      list.replaceChildren()
    }
  }
}
