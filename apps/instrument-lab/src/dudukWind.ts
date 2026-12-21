// One player per worker. Credit comes back when an audio packet finishes
// playing. The worker can keep solving while the UI is busy with WebGL,
// without building up seconds of queued notes on faster computers.
import {jointsWidth} from './dudukProbes'

type Solver = {
  memory:WebAssembly.Memory
  duduk_open():number
  duduk_bridle(freeGap:number):number
  duduk_play(mask:number,pressure:number,opening:number,support:number,tongue:number,shade:number):number
}
export type Gesture={
  key:number,mask:number,pressure:number,push:number,lip:number,gap:number,shade:number,bridle:number,
  tongue:number,modulation:number,repeat:boolean,releaseBlocks:number
}
const samples=128,blocks=6,count=samples*blocks,width=102+jointsWidth+41
const worker=self as unknown as {postMessage(data:unknown,transfer?:Transferable[]):void}
const channel=new MessageChannel()
let speaker:MessagePort,generation=0
let filled:Int32Array|undefined,back=0
const slots:Float32Array[]=[]
let voice:Solver|undefined,credit=0,working=false
let now:Gesture|undefined,hold=0,attack=0,release=0,lastAir=0
const slurBlocks=16
let from:Gesture|undefined,moving=0
let releaseLength=32,phase=0
const requests:Gesture[]=[]
function wake(){
  if(working||!voice||!credit||(!requests.length&&!hold&&(!now||now.key===-1)))return
  working=true
  channel.port2.postMessage(null)
}
function failed(err:unknown){
  voice=undefined
  worker.postMessage({error:String(err)})
}
// Give the fingers time to settle before the first breath. Send a real
// resting pose even when the audio graph is still suspended.
function prepare(s:Solver,bridle:number){
  generation++
  speaker.postMessage({reset:true})
  if(s.duduk_open()!==samples||!s.duduk_bridle(bridle))throw Error('Cannot open the reed model')
  let ptr=0
  for(let i=0;i<42;i++){
    ptr=s.duduk_play(0,0,300,0,0,1)
    if(!ptr)throw Error('Cannot seat the fingers')
  }
  const pose=new Float32Array(s.memory.buffer,ptr+12*samples,width).slice()
  requests.length=0;hold=0;attack=0;release=0;lastAir=0;phase=0;now=undefined;credit=7
  from=undefined;moving=0
  speaker.postMessage({ready:true,pose,bridle,generation},[pose.buffer])
}
channel.port1.onmessage=()=>{
  working=false
  if(!voice)return
  try{
    if(filled&&Atomics.load(filled,0)===slots.length){
      // Only the worker waits. Return to its task queue for any input
      // even when the audio context is suspended.
      Atomics.wait(filled,0,slots.length,20)
      wake();return
    }
    // Preserve a light tap and leave time for the tongue to intervene
    // between repeated notes. A held fingering can change legato.
    const waiting=requests[0]?.key
    if(waiting!==undefined&&(!hold||now?.key===waiting||now?.key===-1&&hold<=16||
        now?.key!==-1&&waiting>=0&&hold>3&&hold<=10)){
      const next=requests.shift()!
      if(!voice.duduk_bridle(next.bridle))throw Error('Bridle outside the trial range')
      if(next.key!==now?.key||next.repeat){
        attack=next.key>=0&&(!now||now.key===-1||next.repeat)?63:0
        from=next.key>=0&&!attack?now:undefined
        moving=from?slurBlocks:0
        releaseLength=next.releaseBlocks
        release=next.key<0?releaseLength:0
        hold=next.key<0?20:attack?14:3
      }else if(next.key<0&&next.bridle!==now.bridle)hold=Math.max(hold,12)
      now=next
    }
    if(!now)return
    const {mask,pressure,push,gap,lip,shade}=now
    const slot=slots[back]
    const t=performance.now(),out=slot?slot.subarray(3):new Float32Array(count*3+width)
    for(let j=0;j<blocks;j++){
      // Hold the tongue for 26 blocks (69 ms), just into the 104 ms
      // relaxation of the initial push. Lifting earlier lets the air
      // escape before a short low E can speak. No new stroke within a slur.
      const tongue=attack>37?now.tongue:0
      const u=Math.min(1,attack/39)
      // Start the finger stroke now. Move breath and embouchure over
      // the next 43 ms while the pad travels across the rim.
      let breath=pressure,jaw=gap,roll=lip
      if(moving&&from){
        moving--
        const p=1-moving/slurBlocks,z=p*p*(3-2*p)
        breath=from.pressure+(pressure-from.pressure)*z
        jaw=from.gap+(gap-from.gap)*z
        roll=from.lip+(lip-from.lip)*z
      }
      // The wheel moves the jaw and breath together, in solver time.
      const sway=now.modulation*Math.sin(phase)
      phase=(phase+2*Math.PI*4.8*samples/48000)%(2*Math.PI)
      const air=release?lastAir*release/releaseLength:breath*(1+push*u*u*(3-2*u))*(1+.015*sway)
      if(attack>0)attack--
      if(release>0)release--
      else lastAir=air
      const ptr=voice.duduk_play(mask,air,jaw*(1+.025*sway),roll,tongue,shade)
      if(!ptr)throw Error('Wind solver refused this gesture')
      const v=new Float32Array(voice.memory.buffer,ptr,3*samples+width)
      for(let ch=0;ch<3;ch++)
        out.set(v.subarray(ch*samples,(ch+1)*samples),count*ch+j*samples)
      if(j+1===blocks)out.set(v.subarray(3*samples),3*count)
    }
    if(hold)hold--
    const elapsed=performance.now()-t,tail=now.key===-1&&!hold
    if(filled&&slot){
      slot[0]=generation;slot[1]=elapsed;slot[2]=Number(tail)
      back=(back+1)%slots.length
      Atomics.add(filled,0,1)
    }else{
      credit--
      speaker.postMessage({out,elapsed,tail,generation},[out.buffer])
    }
    wake()
  }catch(err){failed(err)}
}
self.onmessage=async e=>{
  try{
    if(e.data.module){
      speaker=e.data.speaker
      const {ring,stride}=e.data
      if(ring){
        filled=new Int32Array(ring,0,1)
        for(let offset=4;offset<ring.byteLength;offset+=4*stride)
          slots.push(new Float32Array(ring,offset,stride))
      }
      speaker.onmessage=({data})=>{
        if(data===generation){credit++;wake()}
      }
      const {instance}=await WebAssembly.instantiate(e.data.module as ArrayBuffer)
      voice=instance.exports as unknown as Solver
      prepare(voice,e.data.bridle)
      return
    }
    if(e.data.reset&&voice){
      prepare(voice,e.data.bridle)
      return
    }
    if(e.data.shape){
      const shape:Gesture=e.data.shape
      // A pressure or bend update may arrive before its strike is consumed.
      if(requests.at(-1)?.key===shape.key){
        const prior=requests.pop()!
        shape.repeat ||= prior.repeat
        if(shape.key<0)shape.releaseBlocks=prior.releaseBlocks
      }
      if(requests.length>=6)requests.splice(0,requests.length-1)
      requests.push(shape)
    }
    wake()
  }catch(err){failed(err)}
}
