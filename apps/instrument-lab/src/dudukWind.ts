// One player per worker. Credit comes back when an audio packet finishes
// playing. The worker can keep solving while the UI is busy with WebGL,
// without building up seconds of queued notes on faster computers.
import {jointsWidth} from './dudukProbes'
import {Articulation,type Gesture,type Solver} from './dudukArticulation'

const samples=128,blocks=6,count=samples*blocks,width=102+jointsWidth+41
const worker=self as unknown as {postMessage(data:unknown,transfer?:Transferable[]):void}
const channel=new MessageChannel()
let speaker:MessagePort,generation=0
let filled:Int32Array|undefined,back=0
const slots:Float32Array[]=[]
let voice:Solver|undefined,credit=0,working=false
let player=new Articulation()
function wake(){
  if(working||!voice||!credit||!player.active)return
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
  player=new Articulation();credit=7
  speaker.postMessage({ready:true,pose,bridle,generation},[pose.buffer])
}
channel.port1.onmessage=()=>{
  working=false
  if(!voice||!player.active)return
  try{
    if(filled&&Atomics.load(filled,0)===slots.length){
      // Only the worker waits. Return to its task queue for any input
      // even when the audio context is suspended.
      Atomics.wait(filled,0,slots.length,20)
      wake();return
    }
    const slot=slots[back]
    const t=performance.now(),out=slot?slot.subarray(3):new Float32Array(count*3+width)
    for(let j=0;j<blocks;j++){
      const ptr=player.block(voice)
      const v=new Float32Array(voice.memory.buffer,ptr,3*samples+width)
      for(let ch=0;ch<3;ch++)
        out.set(v.subarray(ch*samples,(ch+1)*samples),count*ch+j*samples)
      if(j+1===blocks)out.set(v.subarray(3*samples),3*count)
    }
    const elapsed=performance.now()-t,tail=!player.active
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
      player.enqueue(shape,e.data.time)
    }
    wake()
  }catch(err){failed(err)}
}
